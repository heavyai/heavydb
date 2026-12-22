/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file CreateAndDropTableDdlTest.cpp
 * @brief Test suite for CREATE and DROP DDL commands for tables and foreign tables
 *
 */

#include <gtest/gtest.h>
#include <array>
#include <boost/algorithm/string/case_conv.hpp>
#include <boost/algorithm/string/join.hpp>
#include <boost/filesystem.hpp>
#include <chrono>
#include <cmath>
#include <future>
#include <limits>
#include <set>
#include <sstream>

#include "Calcite/Calcite.h"
#include "Catalog/DdlCommandExecutor.h"
#include "Catalog/ForeignTable.h"
#include "Catalog/TableConstraints.h"
#include "Catalog/TableDescriptor.h"
#include "DBHandlerTestHelpers.h"
#include "DataMgr/FileMgr/FileBuffer.h"
#include "Fragmenter/FragmentDefaultValues.h"
#include "LockMgr/LockMgr.h"
#include "Parser/ParserNode.h"
#include "QueryEngine/RelAlgOptimizer.h"
#include "Shared/JsonUtils.h"
#include "Shared/SysDefinitions.h"
#include "Shared/scope.h"
#include "TestHelpers.h"
#include "ThriftHandler/CommandLineOptions.h"
#include "Utils/DdlUtils.h"

class MockCalcite : public Calcite {
 public:
  struct UpdateMetadataError : public std::runtime_error {
    UpdateMetadataError() : std::runtime_error("UpdateMetadataError") {}
  };
  void updateMetadata(std::string catalog, std::string table) override {
    throw UpdateMetadataError();
  }
};

extern bool g_enable_fsi;
extern bool g_enable_s3_fsi;
extern bool g_enable_column_level_security;
extern bool g_allow_cpu_retry;
extern bool g_allow_query_step_cpu_retry;
extern bool g_use_query_resultset_cache;

using namespace std;
using namespace TestHelpers;

namespace bf = boost::filesystem;

namespace {
struct ColumnAttributes {
  std::string column_name;
  bool not_null{false};
  int size{-1};
  SQLTypes type;
  SQLTypes sub_type{SQLTypes::kNULLT};
  int precision{0};
  int scale{0};
  EncodingType encoding_type{EncodingType::kENCODING_NONE};
  int encoding_size{0};
};
}  // namespace

class CreateAndDropTableDdlTest : public DBHandlerTestFixture {
 protected:
  void SetUp() override {
    g_enable_fsi = true;
    DBHandlerTestFixture::SetUp();
  }

  std::string getCreateTableQuery(const ddl_utils::TableType table_type,
                                  const std::string& table_name,
                                  const std::string& columns,
                                  bool if_not_exists = false,
                                  bool or_replace = false,
                                  bool temporary_table = false) const {
    return getCreateTableQuery(
        table_type, table_name, columns, {}, if_not_exists, or_replace, temporary_table);
  }

  std::string getCreateTableQuery(const ddl_utils::TableType table_type,
                                  const std::string& table_name,
                                  const std::string& columns,
                                  std::map<std::string, std::string> options,
                                  bool if_not_exists = false,
                                  bool or_replace = false,
                                  bool temporary_table = false) const {
    std::string query{"CREATE "};
    if (or_replace) {
      query += "OR REPLACE ";
    }
    if (temporary_table) {
      query += "TEMPORARY ";
    }
    if (table_type == ddl_utils::TableType::FOREIGN_TABLE) {
      query += "FOREIGN TABLE ";
    } else {
      query += "TABLE ";
    }
    if (if_not_exists) {
      query += "IF NOT EXISTS ";
    }
    query += table_name + columns;
    if (table_type == ddl_utils::TableType::FOREIGN_TABLE) {
      query += " SERVER default_local_delimited";
      options["file_path"] = "'" + getTestFilePath() + "'";
    }
    if (!options.empty()) {
      query += " WITH (";
      bool is_first = true;
      for (auto& [key, value] : options) {
        if (is_first) {
          is_first = false;
        } else {
          query += ", ";
        }
        query += key + " = " + value;
      }
      query += ")";
    }
    query += ";";
    return query;
  }

  std::string getDropTableQuery(const ddl_utils::TableType table_type,
                                const std::string& table_name,
                                bool if_exists = false) {
    std::string query{"DROP "};
    if (table_type == ddl_utils::TableType::FOREIGN_TABLE) {
      query += "FOREIGN TABLE ";
    } else {
      query += "TABLE ";
    }

    if (if_exists) {
      query += "IF EXISTS ";
    }
    query += table_name + ";";
    return query;
  }

  std::string getTestFilePath() const {
    return bf::canonical("../../Tests/FsiDataFiles/example_1.csv").string();
  }

  int createTestUser() {
    sql("CREATE USER test_user (password = 'test_pass');");
    sql("GRANT ACCESS ON DATABASE " + shared::kDefaultDbName + " TO test_user;");
    Catalog_Namespace::UserMetadata user_metadata;
    Catalog_Namespace::SysCatalog::instance().getMetadataForUser("test_user",
                                                                 user_metadata);
    return user_metadata.userId;
  }

  void dropTestUser() {
    loginAdmin();
    sql("DROP USER IF EXISTS test_user;");
  }

  std::string getTableDirPath() {
    const auto& catalog = getCatalog();
    auto base_path = catalog.getDataMgr().getGlobalFileMgr()->getBasePath();
    auto td = catalog.getMetadataForTable("test_foreign_table", false);
    CHECK(td);
    auto table_dir_path = base_path + "table_" + std::to_string(catalog.getDatabaseId()) +
                          "_" + std::to_string(td->tableId);
    return table_dir_path;
  }
};

// Dictionary directories created by CREATE TABLE and removed by DROP TABLE/COLUMN.
class DictionaryDirectoryTest : public CreateAndDropTableDdlTest {
 protected:
  static constexpr const char* kTable = "dict_dir_tbl";

  void SetUp() override {
    CreateAndDropTableDdlTest::SetUp();
    sql(std::string("DROP TABLE IF EXISTS ") + kTable + ";");
  }

  void TearDown() override {
    sql(std::string("DROP TABLE IF EXISTS ") + kTable + ";");
    CreateAndDropTableDdlTest::TearDown();
  }

  std::string createQuery() const {
    return std::string("CREATE TABLE ") + kTable +
           " (id INT, a TEXT ENCODING DICT(32), b TEXT ENCODING DICT(32));";
  }

  std::set<std::string> dictionaryDirectories() const {
    std::set<std::string> dirs;
    const auto prefix = "DB_" + std::to_string(getCatalog().getDatabaseId()) + "_DICT_";
    for (bf::directory_iterator it(bf::path(BASE_PATH) / shared::kDataDirectoryName), end;
         it != end;
         ++it) {
      const auto name = it->path().filename().string();
      // Directories renamed for deletion (DB_<db>_DICT_<id>_<ts>_DELETE_ME) are being
      // removed in the background and cannot be adopted by a new dictionary.
      if (name.rfind(prefix, 0) == 0 && name.find("_DELETE_ME") == std::string::npos) {
        dirs.insert(name);
      }
    }
    return dirs;
  }
};

// Dropping a column that shares a dictionary and then the table used to leave the
// dictionary directory behind (its in-memory refcount was never decremented), so the next
// table to reuse the dictionary id found a non-empty directory.
TEST_F(DictionaryDirectoryTest, DropSharedDictionaryColumnThenTableRemovesDirectory) {
  const auto dirs_before = dictionaryDirectories();
  const std::string shared_create = std::string("CREATE TABLE ") + kTable +
                                    " (a TEXT, b TEXT, SHARED DICTIONARY (b) " +
                                    "REFERENCES " + kTable + "(a));";

  sql(shared_create);
  sql("INSERT INTO " + std::string(kTable) + " VALUES ('x', 'y');");
  ASSERT_EQ(dictionaryDirectories().size(), dirs_before.size() + 1);

  sql(std::string("ALTER TABLE ") + kTable + " DROP COLUMN b;");
  sql(std::string("DROP TABLE ") + kTable + ";");
  ASSERT_EQ(dictionaryDirectories(), dirs_before);

  // The same statement must now succeed instead of aborting on the existing-directory
  // CHECK.
  sql(shared_create);
  ASSERT_NE(getCatalog().getMetadataForTable(kTable, false), nullptr);
}

// A crash between creating a dictionary directory and committing the table leaves an
// empty directory and no catalog rows. Dictionary ids are reused, so the next CREATE
// TABLE finds it; it must reuse the directory, not abort on every retry.
TEST_F(DictionaryDirectoryTest, EmptyDictionaryDirectoryLeftByCrashIsReused) {
  const auto dirs_before = dictionaryDirectories();
  sql(createQuery());
  auto created = dictionaryDirectories();
  for (const auto& dir : dirs_before) {
    created.erase(dir);
  }
  ASSERT_EQ(created.size(), 2u);  // one dictionary for each of the two TEXT columns
  sql(std::string("DROP TABLE ") + kTable + ";");
  ASSERT_EQ(dictionaryDirectories(), dirs_before);

  // Recreate the leftovers of the interrupted CREATE TABLE.
  for (const auto& dir : created) {
    bf::create_directory(bf::path(BASE_PATH) / shared::kDataDirectoryName / dir);
  }

  sql(createQuery());
  // The new dictionaries must have reused the recreated directories. Otherwise this test
  // no longer exercises the reuse path and leaves the empty directories behind.
  auto reused = dictionaryDirectories();
  for (const auto& dir : dirs_before) {
    reused.erase(dir);
  }
  ASSERT_EQ(reused, created);
  ASSERT_NE(getCatalog().getMetadataForTable(kTable, false), nullptr);
  sql("INSERT INTO " + std::string(kTable) + " VALUES (1, 'x', 'y');");
  sqlAndCompareResult(std::string("SELECT a, b FROM ") + kTable + ";", {{"x", "y"}});
}

class CreateTableTest : public CreateAndDropTableDdlTest,
                        public testing::WithParamInterface<ddl_utils::TableType> {
 protected:
  void SetUp() override {
    CreateAndDropTableDdlTest::SetUp();
    sql("DROP VIEW IF EXISTS test_view");
    sql(getDropTableQuery(GetParam(), "test_table", true));
    dropTestUser();
  }

  void TearDown() override {
    g_enable_fsi = true;
    sql("DROP VIEW IF EXISTS test_view");
    sql(getDropTableQuery(GetParam(), "test_table", true));
    dropTestUser();
    CreateAndDropTableDdlTest::TearDown();
  }

  /**
   *
   * @param td - table details returned from the catalog
   * @param table_type - table type
   * @param table_name - expected table name
   * @param column_count - expected number of columns in the table
   * @param user_id - id of user who owns the table. Default value is 0 (admin user id)
   * @param max_fragment_size - expected maximum table fragment size
   * used
   */
  void assertTableDetails(const TableDescriptor* td,
                          const ddl_utils::TableType table_type,
                          const std::string& table_name,
                          const int column_count,
                          const int user_id = shared::kRootUserId,
                          const int max_fragment_size = DEFAULT_FRAGMENT_ROWS) {
    EXPECT_EQ(table_name, td->tableName);
    EXPECT_EQ(Fragmenter_Namespace::FragmenterType::INSERT_ORDER, td->fragType);
    EXPECT_EQ(max_fragment_size, td->maxFragRows);
    EXPECT_EQ(size_t(DEFAULT_MAX_CHUNK_SIZE), size_t(td->maxChunkSize));
    EXPECT_EQ(size_t(DEFAULT_PAGE_SIZE), size_t(td->fragPageSize));
    EXPECT_EQ(DEFAULT_MAX_ROWS, td->maxRows);
    EXPECT_EQ(user_id, td->userId);
    EXPECT_EQ(Data_Namespace::MemoryLevel::DISK_LEVEL, td->persistenceLevel);
    EXPECT_FALSE(td->isView);
    EXPECT_EQ(0, td->nShards);
    EXPECT_EQ(0, td->shardedColumnId);
    EXPECT_EQ("[]", td->keyMetainfo);
    EXPECT_EQ("", td->fragments);
    EXPECT_EQ("", td->partitions);

    if (table_type == ddl_utils::TableType::FOREIGN_TABLE) {
      auto foreign_table = dynamic_cast<const foreign_storage::ForeignTable*>(td);
      ASSERT_NE(nullptr, foreign_table);
      EXPECT_EQ(column_count + 1, td->nColumns);  // +1 for rowid column
      EXPECT_FALSE(td->hasDeletedCol);
      EXPECT_EQ(StorageType::FOREIGN_TABLE, foreign_table->storageType);
      ASSERT_TRUE(foreign_table->options.find("FILE_PATH") !=
                  foreign_table->options.end());
      EXPECT_EQ(getTestFilePath(), foreign_table->options.find("FILE_PATH")->second);
      EXPECT_EQ("default_local_delimited", foreign_table->foreign_server->name);
    } else {
      EXPECT_EQ(column_count + 2, td->nColumns);  // +2 for rowid and $deleted$ columns
      EXPECT_TRUE(td->hasDeletedCol);
      EXPECT_TRUE(td->storageType.empty());
    }
  }

  void assertColumnDetails(const ColumnAttributes expected,
                           const ColumnDescriptor* column) {
    EXPECT_EQ(expected.column_name, column->columnName);
    EXPECT_TRUE(column->sourceName.empty());
    EXPECT_TRUE(column->chunks.empty());
    EXPECT_FALSE(column->isSystemCol);
    EXPECT_FALSE(column->isVirtualCol);
    EXPECT_TRUE(column->virtualExpr.empty());
    EXPECT_FALSE(column->isDeletedCol);

    auto& type_info = column->columnType;
    EXPECT_EQ(expected.not_null, type_info.get_notnull());
    EXPECT_EQ(expected.encoding_type, type_info.get_compression());
    EXPECT_EQ(expected.precision, type_info.get_dimension());
    EXPECT_EQ(expected.precision, type_info.get_precision());
    EXPECT_EQ(expected.precision, type_info.get_input_srid());
    EXPECT_EQ(expected.scale, type_info.get_scale());
    EXPECT_EQ(expected.scale, type_info.get_output_srid());
    EXPECT_EQ(expected.size, type_info.get_size());
    EXPECT_EQ(expected.type, type_info.get_type());
    EXPECT_EQ(expected.sub_type, type_info.get_subtype());

    // Comp param contains dictionary id for encoded strings
    if (type_info.get_compression() != kENCODING_DICT) {
      EXPECT_EQ(expected.encoding_size, type_info.get_comp_param());
    }
  }
};

class DropDictionaryColumnTest
    : public CreateAndDropTableDdlTest,
      public testing::WithParamInterface<std::tuple<bool, bool>> {};

TEST_P(DropDictionaryColumnTest, RemovesOnlyOwnedDictionaryReferences) {
  const auto [sharded, shared_dictionary] = GetParam();
  sql("CREATE TABLE drop_dictionary_owner (label TEXT);");
  ScopeGuard cleanup = [&] {
    sql("DROP TABLE IF EXISTS drop_dictionary_child;");
    sql("DROP TABLE drop_dictionary_owner;");
  };
  sql(std::string("CREATE TABLE drop_dictionary_child (id INT, label TEXT") +
      (shared_dictionary
           ? ", SHARED DICTIONARY(label) REFERENCES drop_dictionary_owner(label)"
           : "") +
      (sharded ? ", SHARD KEY(id)) WITH (SHARD_COUNT=2);" : ");"));
  sql("INSERT INTO drop_dictionary_child VALUES (1,'EU'),(2,'US');");
  auto& catalog = getCatalog();
  const auto td = catalog.getMetadataForTable("drop_dictionary_child", false);
  const auto cd = catalog.getMetadataForColumn(td->tableId, "label");
  const auto dictionary_id = cd->columnType.get_comp_param();
  ASSERT_GT(dictionary_id, 0);

  sql("ALTER TABLE drop_dictionary_child DROP COLUMN label;");

  auto tables = catalog.getPhysicalTablesDescriptors(td, false);
  if (sharded) {
    tables.push_back(td);
  }
  for (const auto table : tables) {
    EXPECT_EQ(nullptr, catalog.getMetadataForColumn(table->tableId, "label"));
  }
  auto& sqlite = catalog.getSqliteConnector();
  sqlite.query("SELECT refcount FROM mapd_dictionaries WHERE dictid=" +
               std::to_string(dictionary_id));
  if (shared_dictionary) {
    ASSERT_EQ(1u, sqlite.getNumRows());
    EXPECT_EQ(1, sqlite.getData<int>(0, 0));
    ASSERT_NE(nullptr, catalog.getMetadataForDict(dictionary_id, false));
    EXPECT_EQ(1, catalog.getMetadataForDict(dictionary_id, false)->refcount);
  } else {
    EXPECT_EQ(0u, sqlite.getNumRows());
    EXPECT_EQ(nullptr, catalog.getMetadataForDict(dictionary_id, false));
  }
  sql("INSERT INTO drop_dictionary_owner VALUES ('still usable');");
  sqlAndCompareResult("SELECT label FROM drop_dictionary_owner;", {{"still usable"}});
  sqlAndCompareResult("SELECT id FROM drop_dictionary_child ORDER BY id;",
                      {{int64_t(1)}, {int64_t(2)}});
}

INSTANTIATE_TEST_SUITE_P(SharedAndSharded,
                         DropDictionaryColumnTest,
                         testing::Combine(testing::Bool(), testing::Bool()));

class TableConstraintTest : public CreateAndDropTableDdlTest {
 protected:
  void SetUp() override {
    CreateAndDropTableDdlTest::SetUp();
    for (const auto td : getCatalog().getAllTableMetadata()) {
      existing_tables_.insert(td->tableId);
    }
  }

  void TearDown() override {
    loginAdmin();
    std::vector<std::string> tables;
    for (const auto td : getCatalog().getAllTableMetadata()) {
      if (existing_tables_.count(td->tableId) || td->shard >= 0) {
        continue;
      }
      tables.push_back(std::string(td->isView             ? "VIEW "
                                   : td->isForeignTable() ? "FOREIGN TABLE "
                                                          : "TABLE ") +
                       td->tableName);
      for (const auto& constraint : getCatalog().getTableConstraints(td)) {
        if (constraint.foreign_key_reference) {
          getCatalog().dropTableConstraint(td, *constraint.name);
        }
      }
    }
    for (const auto& table : tables) {
      sql("DROP " + table + ";");
    }
    CreateAndDropTableDdlTest::TearDown();
  }

 private:
  std::set<int> existing_tables_;
};

class ForeignKeyJoinEliminationTest : public TableConstraintTest {
 protected:
  template <class Check>
  void forEachMode(Check check) {
    const bool native_rewrite = g_enable_experimental_query_rewrites;
    const bool native_trust = g_trust_unenforced_table_constraints;
    const bool planner_rewrite = system_parameters_.enable_experimental_query_rewrites;
    const bool planner_trust = system_parameters_.trust_unenforced_table_constraints;
    ScopeGuard restore = [&] {
      g_enable_experimental_query_rewrites = native_rewrite;
      g_trust_unenforced_table_constraints = native_trust;
      system_parameters_.enable_experimental_query_rewrites = planner_rewrite;
      system_parameters_.trust_unenforced_table_constraints = planner_trust;
    };
    for (bool rewrite : {false, true}) {
      for (bool trust : {false, true}) {
        SCOPED_TRACE(::testing::Message()
                     << "rewrites=" << rewrite << ", trust=" << trust);
        g_enable_experimental_query_rewrites = rewrite;
        g_trust_unenforced_table_constraints = trust;
        system_parameters_.enable_experimental_query_rewrites = rewrite;
        system_parameters_.trust_unenforced_table_constraints = trust;
        check(rewrite && trust);
      }
    }
  }

  bool hasJoin(const std::string& query) {
    TQueryResult result;
    sql(result, "EXPLAIN PLAN " + query);
    const auto& plan = result.row_set.columns.at(0).data.str_col.at(0);
    return plan.find("RelLeftDeepInnerJoin") != std::string::npos ||
           plan.find("RelJoin(") != std::string::npos;
  }
};

TEST_F(ForeignKeyJoinEliminationTest, NullExtendedForeignKeyMustStillMatch) {
  sql("CREATE TABLE elim_dim (id INT NOT NULL, PRIMARY KEY (id));");
  sql("CREATE TABLE elim_left (id INT NOT NULL);");
  sql("CREATE TABLE elim_fact (id INT NOT NULL, fk INT NOT NULL, "
      "FOREIGN KEY (fk) REFERENCES elim_dim(id));");
  sql("INSERT INTO elim_dim VALUES (10), (11);");
  sql("INSERT INTO elim_left VALUES (1), (2), (3);");
  sql("INSERT INTO elim_fact VALUES (1,10), (2,11);");
  forEachMode([&](bool) {
    sqlAndCompareResult(
        "SELECT l.id FROM elim_left l LEFT JOIN elim_fact f ON f.id=l.id "
        "JOIN elim_dim d ON f.fk=d.id ORDER BY 1",
        {{i(1)}, {i(2)}});
  });
}

TEST_F(ForeignKeyJoinEliminationTest, EliminateOnlyLosslessUnusedDimension) {
  sql("CREATE TABLE elim_dim (id INT NOT NULL, label INT, PRIMARY KEY (id));");
  sql("CREATE TABLE elim_fact (id INT NOT NULL, fk INT NOT NULL, "
      "FOREIGN KEY (fk) REFERENCES elim_dim(id));");
  sql("CREATE TABLE elim_nullable (fk INT, FOREIGN KEY (fk) REFERENCES elim_dim(id));");
  sql("INSERT INTO elim_dim VALUES (10,1),(11,2);");
  sql("INSERT INTO elim_fact VALUES (1,10),(2,10),(3,11);");
  sql("INSERT INTO elim_nullable VALUES (10),(NULL);");
  const std::string join = " FROM elim_fact f JOIN elim_dim d ON f.fk=d.id";
  forEachMode([&](bool can_eliminate) {
    EXPECT_EQ(!can_eliminate, hasJoin("SELECT f.id" + join));
    EXPECT_EQ(!can_eliminate, hasJoin("SELECT COUNT(*)" + join));
    sqlAndCompareResult("SELECT COUNT(*)" + join, {{i(3)}});
    sqlAndCompareResult("SELECT COUNT(*) FROM elim_fact f, elim_dim d WHERE f.fk=d.id",
                        {{i(3)}});
    sqlAndCompareResult(
        "SELECT f.id, n.fk" + join + " JOIN elim_nullable n ON n.fk=f.fk ORDER BY 1",
        {{i(1), i(10)}, {i(2), i(10)}});
    sqlAndCompareResult("SELECT f.id" + join + " ORDER BY 1", {{i(1)}, {i(2)}, {i(3)}});
    EXPECT_TRUE(hasJoin("SELECT d.label" + join));
    EXPECT_TRUE(hasJoin("SELECT f.id" + join + " AND d.label=1"));
    EXPECT_TRUE(
        hasJoin("SELECT f.id FROM elim_fact f "
                "JOIN (SELECT id FROM elim_dim WHERE id>10) d ON f.fk=d.id"));
    const std::string nullable =
        "SELECT f.fk FROM elim_nullable f JOIN elim_dim d ON f.fk=d.id";
    EXPECT_TRUE(hasJoin(nullable));
    sqlAndCompareResult(nullable, {{i(10)}});
  });
}

TEST_F(ForeignKeyJoinEliminationTest, SameTableNameInAnotherDatabaseIsNotTheParent) {
  sql("CREATE TABLE elim_parent (id INT NOT NULL, PRIMARY KEY (id));");
  sql("CREATE TABLE elim_child (fk INT NOT NULL, FOREIGN KEY (fk) REFERENCES "
      "elim_parent(id));");
  sql("INSERT INTO elim_parent VALUES (10),(11);");
  sql("INSERT INTO elim_child VALUES (10),(11);");
  sql("CREATE DATABASE elim_other_db;");
  ScopeGuard cleanup = [&] {
    loginAdmin();
    sql("DROP DATABASE IF EXISTS elim_other_db;");
  };
  login(getCurrentUser().userName, "", "elim_other_db");
  sql("CREATE TABLE elim_parent (id INT NOT NULL, PRIMARY KEY (id));");
  sql("INSERT INTO elim_parent VALUES (11);");
  loginAdmin();

  const std::string foreign_join =
      "SELECT c.fk FROM elim_child c JOIN elim_other_db.elim_parent p ON c.fk=p.id";
  forEachMode([&](bool) {
    EXPECT_TRUE(hasJoin(foreign_join));
    sqlAndCompareResult(foreign_join, {{i(11)}});
  });
}

class JoinRewriteRowsTest : public TableConstraintTest {
 protected:
  void checkPairedExistsCounts();

  void checkResults(const std::string& query, const ExpectedResult& expected) {
    SCOPED_TRACE(query);
    const auto rewrites = system_parameters_.enable_experimental_query_rewrites;
    const auto trust = system_parameters_.trust_unenforced_table_constraints;
    ScopeGuard restore = [&] {
      system_parameters_.enable_experimental_query_rewrites = rewrites;
      system_parameters_.trust_unenforced_table_constraints = trust;
    };
    for (const bool enabled : {false, true}) {
      SCOPED_TRACE(enabled);
      system_parameters_.enable_experimental_query_rewrites = enabled;
      system_parameters_.trust_unenforced_table_constraints = enabled;
      sqlAndCompareResult(query, expected);
    }
  }
};

TEST_F(JoinRewriteRowsTest, MembershipReadsColumnarSubqueryKeys) {
  const bool saved_layout = g_enable_columnar_output;
  ScopeGuard restore = [&] { g_enable_columnar_output = saved_layout; };
  sql("CREATE TABLE col_probe (id INT NOT NULL, k INT, s TEXT ENCODING DICT(32));");
  sql("CREATE TABLE col_keys (k INT, s TEXT ENCODING DICT(32));");
  sql("INSERT INTO col_probe VALUES (1,1,'z'),(2,2,'b'),(3,3,'a'),(4,NULL,NULL);");
  sql("INSERT INTO col_keys VALUES (2,'b'),(4,'a');");
  for (const bool global_layout : {false, true}) {
    SCOPED_TRACE(global_layout);
    g_enable_columnar_output = global_layout;
    const std::string select =
        global_layout ? "SELECT " : "SELECT /*+ columnar_output */ ";
    checkResults("SELECT id FROM col_probe WHERE k NOT IN (" + select +
                     "k FROM col_keys) ORDER BY 1",
                 {{i(1)}, {i(3)}});
    checkResults("SELECT id FROM col_probe WHERE s NOT IN (" + select +
                     "s FROM col_keys) ORDER BY 1",
                 {{i(1)}});
  }
  sql("INSERT INTO col_keys VALUES (NULL,NULL);");
  checkResults("SELECT id FROM col_probe WHERE k NOT IN (SELECT k FROM col_keys)",
               ExpectedResult{});
}

TEST_F(JoinRewriteRowsTest, PayloadGroupingPreservesWindowMultiplicity) {
  sql("CREATE TABLE rw_payload (k INT, a INT NOT NULL, b INT NOT NULL);");
  sql("INSERT INTO rw_payload VALUES (1,12,3), (1,6,2), (1,6,2), (NULL,5,0);");
  checkResults(
      "SELECT DISTINCT COUNT(*) OVER () FROM rw_payload f JOIN "
      "(SELECT k, MIN(b) AS v FROM rw_payload GROUP BY k) s ON f.k=s.k WHERE f.a>s.v",
      {{i(3)}});
}

TEST_F(JoinRewriteRowsTest, ComputedSumUsesOnlyMatchingFactRows) {
  sql("CREATE TABLE rw_dim (k INT NOT NULL, x INT NOT NULL, PRIMARY KEY(k));");
  sql("CREATE TABLE rw_fact (dk INT, a INT NOT NULL, b INT NOT NULL, "
      "FOREIGN KEY(dk) REFERENCES rw_dim(k));");
  sql("INSERT INTO rw_dim VALUES (1,10),(2,20);");
  sql("INSERT INTO rw_fact VALUES (1,12,3),(1,6,2),(NULL,5,0);");
  const std::string query =
      "SELECT d.k,d.x,SUM(f.a/f.b) FROM rw_dim d JOIN rw_fact f "
      "ON f.dk=d.k GROUP BY d.k,d.x";
  checkResults(query, {{i(1), i(10), i(7)}});
  sql("INSERT INTO rw_fact VALUES (1,5,0);");
  const auto old = system_parameters_.enable_experimental_query_rewrites;
  const auto trust = system_parameters_.trust_unenforced_table_constraints;
  ScopeGuard restore = [&] {
    system_parameters_.enable_experimental_query_rewrites = old;
    system_parameters_.trust_unenforced_table_constraints = trust;
  };
  system_parameters_.trust_unenforced_table_constraints = true;
  for (bool enabled : {false, true}) {
    system_parameters_.enable_experimental_query_rewrites = enabled;
    EXPECT_THROW(sql(query), TDBException);
  }
}

TEST_F(JoinRewriteRowsTest, DivisionCanProduceNullMembershipKeys) {
  const bool old = g_null_div_by_zero;
  ScopeGuard restore = [&] { g_null_div_by_zero = old; };
  g_null_div_by_zero = true;
  sql("CREATE TABLE rw_div (x INT NOT NULL, y INT NOT NULL);");
  sql("CREATE TABLE rw_probe (k INT NOT NULL);");
  sql("INSERT INTO rw_div VALUES (4,2), (1,0);");
  sql("INSERT INTO rw_probe VALUES (2),(7);");
  checkResults("SELECT x/y FROM rw_div ORDER BY x", {{Null}, {i(2)}});
  checkResults("SELECT k FROM rw_probe WHERE k NOT IN (SELECT x/y FROM rw_div)",
               ExpectedResult{});
}

TEST_F(JoinRewriteRowsTest, ValueIdentifierInAggregateExpression) {
  sql("CREATE TABLE rw_value (value INT);");
  sql("INSERT INTO rw_value VALUES (3),(8);");
  checkResults("SELECT SUM(value) FROM rw_value", {{i(11)}});
  checkResults("SELECT SUM(value + 1) FROM rw_value", {{i(13)}});
}

TEST_F(JoinRewriteRowsTest, WrittenPairJoinPreservesDuplicateCandidates) {
  sql("CREATE TABLE rw_pairs (k INT, v INT);");
  sql("INSERT INTO rw_pairs VALUES (1,10),(1,10),(1,20),(2,30);");
  const std::string pairs =
      "SELECT a.k,a.v FROM rw_pairs a JOIN rw_pairs b ON a.k=b.k AND a.v<>b.v";
  const auto query = [&](const std::string& distinct) {
    return "SELECT t.v,COUNT(*) FROM rw_pairs t JOIN (" + pairs + distinct +
           ") p ON p.k=t.k AND p.v=t.v GROUP BY t.v ORDER BY t.v";
  };
  checkResults(query(" GROUP BY a.k,a.v"), {{i(10), i(2)}, {i(20), i(1)}});
  checkResults(query(""), {{i(10), i(4)}, {i(20), i(2)}});
}

TEST_F(JoinRewriteRowsTest, DifferentValueDoesNotCreatePeersForSingletonGroups) {
  sql("CREATE TABLE rw_singleton (b INT, v INT);");
  sql("INSERT INTO rw_singleton VALUES (4,0), (2,5), (3,4), (6,2), (5,7);");
  checkResults(
      "SELECT l.b, COUNT(*) FROM rw_singleton l WHERE EXISTS "
      "(SELECT 1 FROM rw_singleton r WHERE r.b=l.b AND r.v<>l.v) GROUP BY l.b",
      ExpectedResult{});
}

TEST_F(JoinRewriteRowsTest, AntiMembershipCountsOnlyGroupsWithNoPositivePeer) {
  sql("CREATE TABLE rw_peer (a INT, b INT, v INT);");
  sql("INSERT INTO rw_peer VALUES (2,3,1), (1,3,5), (6,3,6), (2,6,0), (3,6,0);");
  checkResults(
      "SELECT l.b, COUNT(*) FROM rw_peer l "
      "WHERE EXISTS (SELECT 1 FROM rw_peer r WHERE r.b=l.b AND r.a<>l.a) "
      "AND NOT EXISTS (SELECT 1 FROM rw_peer r WHERE r.b=l.b AND r.a<>l.a "
      "AND r.v>0) GROUP BY l.b",
      {{i(6), i(2)}});
}

TEST_F(JoinRewriteRowsTest, LeftJoinHavingPreservesMixedGroups) {
  sql("CREATE TABLE rw_left (id INT, k INT);");
  sql("INSERT INTO rw_left VALUES (1, 1), (2, 1), (3, 2);");
  sql("CREATE TABLE rw_right (id INT NOT NULL, v INT);");
  sql("INSERT INTO rw_right VALUES (1, 10), (1, NULL), (3, -5);");
  checkResults(
      "SELECT l.k, SUM(r.v), COUNT(*), SUM(l.id) FROM rw_left l "
      "LEFT JOIN rw_right r ON l.id = r.id GROUP BY l.k HAVING SUM(r.v) > 0;",
      {{i(1), i(10), i(3), i(4)}});
  checkResults(
      "SELECT r.id, SUM(r.v) FROM rw_left l LEFT JOIN rw_right r "
      "ON l.id = r.id GROUP BY r.id HAVING SUM(r.v) > 0;",
      {{i(1), i(10)}});
}

TEST_F(JoinRewriteRowsTest, DistinctWindowCountsCrossJoinRows) {
  sql("CREATE TABLE rw_window_rows (k INTEGER, v INTEGER);");
  sql("INSERT INTO rw_window_rows VALUES (1,5), (1,6), (2,1);");
  const std::string from = " FROM rw_window_rows, (VALUES (1), (2)) AS v(x)";
  ScopeGuard restore = [&,
                        rewrites = system_parameters_.enable_experimental_query_rewrites,
                        cache = g_use_query_resultset_cache] {
    system_parameters_.enable_experimental_query_rewrites = rewrites;
    g_use_query_resultset_cache = cache;
  };
  g_use_query_resultset_cache = false;
  for (const bool enabled : {false, true}) {
    SCOPED_TRACE(enabled);
    system_parameters_.enable_experimental_query_rewrites = enabled;
    sqlAndCompareResult("SELECT DISTINCT COUNT(*) OVER () AS c" + from, {{i(6)}});
    sqlAndCompareResult("SELECT COUNT(*) OVER () AS c" + from,
                        {{i(6)}, {i(6)}, {i(6)}, {i(6)}, {i(6)}, {i(6)}});
    sqlAndCompareResult("SELECT DISTINCT COUNT(*) OVER () AS c" + from + " WHERE k=9",
                        ExpectedResult{});
    sqlAndCompareResult("SELECT DISTINCT COUNT(*) OVER () FROM rw_window_rows WHERE k=1",
                        {{i(2)}});
  }
}

TEST_F(JoinRewriteRowsTest, AggregateKeysetDoesNotTrimWindowInput) {
  sql("CREATE TABLE rw_fact (k INT, g INT, v INT);");
  sql("INSERT INTO rw_fact VALUES (1, 1, 10), (2, 1, 20);");
  sql("CREATE TABLE rw_keys (x INT, keep INT);");
  sql("INSERT INTO rw_keys VALUES (2, 1), (1, 0);");
  checkResults(
      "SELECT s.x, a.m FROM rw_keys s JOIN "
      "(SELECT k, MAX(w) AS m FROM "
      "(SELECT k, SUM(v) OVER (PARTITION BY g) AS w FROM rw_fact) t "
      "GROUP BY k) a ON s.x = a.k WHERE s.keep = 1;",
      {{i(2), i(30)}});
}

TEST_F(JoinRewriteRowsTest, LeftJoinWindowSeesUnmatchedRows) {
  sql("CREATE TABLE rw_left (k INT NOT NULL, PRIMARY KEY(k));");
  sql("INSERT INTO rw_left VALUES (1), (2);");
  sql("CREATE TABLE rw_right (id INT, k INT);");
  sql("INSERT INTO rw_right VALUES (10, 1);");
  checkResults(
      "SELECT n, SUM(id) FROM (SELECT COUNT(*) OVER () AS n, r.id "
      "FROM rw_left l LEFT JOIN rw_right r ON l.k = r.k) t "
      "GROUP BY n HAVING SUM(id) > 0;",
      {{i(2), i(10)}});
}

TEST_F(JoinRewriteRowsTest, CompositeKeyPruningRetainsWindowPartition) {
  sql("CREATE TABLE rw_fact (k1 INT, k2 INT, v INT, g INT);");
  sql("INSERT INTO rw_fact VALUES (1,1,10,1), (1,2,20,1), (2,2,30,2);");
  sql("CREATE TABLE rw_dim (k1 INT NOT NULL, k2 INT NOT NULL, p INT, PRIMARY "
      "KEY(k1,k2));");
  sql("INSERT INTO rw_dim VALUES (1,1,1), (2,2,0);");
  checkResults(
      "SELECT a.k1, a.k2, a.s FROM (SELECT k1, k2, SUM(w) AS s FROM "
      "(SELECT k1, k2, SUM(v) OVER (PARTITION BY g) AS w FROM rw_fact) t "
      "GROUP BY k1, k2) a JOIN rw_dim d ON a.k1=d.k1 AND a.k2=d.k2 WHERE d.p=1;",
      {{i(1), i(1), i(30)}});
}

TEST_F(JoinRewriteRowsTest, DifferentValueKeysetPreservesRankedRows) {
  sql("CREATE TABLE rw_pair (k INT, v INT);");
  sql("INSERT INTO rw_pair VALUES (1,5), (1,6), (2,1);");
  checkResults(
      "SELECT o.k, o.v FROM rw_pair o WHERE o.k=1 AND EXISTS ("
      "SELECT 1 FROM (SELECT k, v FROM (SELECT k, v, ROW_NUMBER() OVER "
      "(ORDER BY v) AS rn FROM rw_pair) w WHERE rn=1) d "
      "WHERE d.k=o.k AND d.v<>o.v);",
      {});
}

TEST_F(JoinRewriteRowsTest, ForeignKeyAggregateWindowSeesOnlyJoinedRows) {
  sql("CREATE TABLE rw_dim (k INT NOT NULL, name TEXT, PRIMARY KEY(k));");
  sql("CREATE TABLE rw_fact (id INT NOT NULL, dk INT, a INT, b INT, PRIMARY KEY(id), "
      "FOREIGN KEY(dk) REFERENCES rw_dim(k));");
  sql("INSERT INTO rw_dim VALUES (1, 'c');");
  sql("INSERT INTO rw_fact VALUES (5, 1, 4, 2), (7, NULL, 4, 6);");
  checkResults(
      "SELECT k, name, SUM(w) FROM "
      "(SELECT d.k, d.name, SUM(f.b) OVER (PARTITION BY f.a) AS w "
      "FROM rw_dim d JOIN rw_fact f ON f.dk = d.k) t GROUP BY k, name;",
      {{i(1), "c", i(2)}});
}

TEST_F(JoinRewriteRowsTest, ScalarCountOfMembershipCountsRowsNotKeys) {
  sql("CREATE TABLE rw_candidates (k INT);");
  sql("CREATE TABLE rw_keys (k INT);");
  sql("INSERT INTO rw_candidates VALUES (1), (1), (2), (NULL);");
  sql("INSERT INTO rw_keys VALUES (1), (1), (3);");
  checkResults("SELECT COUNT(*) FROM rw_candidates WHERE k IN (SELECT k FROM rw_keys);",
               {{i(2)}});
}

TEST_F(JoinRewriteRowsTest, PairSupersetMustPreserveItsOwnFiltersAndScan) {
  sql("CREATE TABLE rw_pair (k INT, v INT, quantity INT);");
  sql("INSERT INTO rw_pair VALUES (1,10,10), (1,20,1);");
  checkResults(
      "SELECT a.k,a.v FROM rw_pair a JOIN ("
      "SELECT p.k,p.v,MIN(TRUE) marker FROM "
      "(SELECT k,v,quantity*2 AS q FROM rw_pair) p JOIN rw_pair d "
      "ON p.k=d.k AND p.v<>d.v WHERE p.q>10 GROUP BY p.k,p.v) e "
      "ON a.k=e.k AND a.v=e.v ORDER BY a.v;",
      {{i(1), i(10)}});
  checkResults(
      "SELECT o.k,o.v FROM (SELECT b.k,b.v FROM rw_pair a JOIN rw_pair b "
      "ON a.k=b.k WHERE a.quantity>5) o JOIN "
      "(SELECT p.k,p.v,MIN(TRUE) marker FROM rw_pair p JOIN rw_pair d "
      "ON p.k=d.k AND p.v<>d.v WHERE p.quantity>5 GROUP BY p.k,p.v) e "
      "ON o.k=e.k AND o.v=e.v ORDER BY o.v;",
      {{i(1), i(10)}});
  sql("CREATE TABLE rw_alias (k INT,v INT);");
  sql("INSERT INTO rw_alias VALUES (1,2), (2,9), (1,3);");
  checkResults(
      "SELECT o.k,o.v FROM "
      "(SELECT t1.k,t1.v FROM rw_alias t1 JOIN rw_alias t2 ON t1.v=t2.k) o "
      "JOIN (SELECT p.k,p.v,MIN(TRUE) marker FROM "
      "(SELECT t2.k,t2.v FROM rw_alias t1 JOIN rw_alias t2 ON t1.v=t2.k) p "
      "JOIN rw_alias d ON p.k=d.k AND p.v<>d.v GROUP BY p.k,p.v) a "
      "ON o.k=a.k AND o.v=a.v;",
      {});
}

TEST_F(JoinRewriteRowsTest, ExtremaDoesNotEquateDistinctScalarSubqueries) {
  sql("CREATE TABLE rw_part (k INT NOT NULL, sz INT, PRIMARY KEY(k));");
  sql("CREATE TABLE rw_price (pk INT NOT NULL, sk INT NOT NULL, price INT);");
  sql("INSERT INTO rw_part VALUES (1,15);");
  sql("INSERT INTO rw_price VALUES (1,1,10), (1,2,20), (1,3,30);");
  checkResults(
      "SELECT ps.pk,ps.sk,p.sz FROM rw_part p,rw_price ps "
      "WHERE p.k=ps.pk AND p.sz=15 "
      "AND ps.price>(SELECT AVG(price) FROM rw_price) "
      "AND ps.price=(SELECT MIN(ps2.price) FROM rw_price ps2 WHERE ps2.pk=p.k "
      "AND ps2.price>(SELECT AVG(price) FROM rw_price WHERE sk=1));",
      {});
}

void JoinRewriteRowsTest::checkPairedExistsCounts() {
  const auto old_rewrites = system_parameters_.enable_experimental_query_rewrites;
  const auto old_trust = system_parameters_.trust_unenforced_table_constraints;
  ScopeGuard restore_options = [&, use_cache = g_use_query_resultset_cache] {
    system_parameters_.enable_experimental_query_rewrites = old_rewrites;
    system_parameters_.trust_unenforced_table_constraints = old_trust;
    g_use_query_resultset_cache = use_cache;
  };
  g_use_query_resultset_cache = false;
  const auto check_counts = [&](const std::string& query,
                                const ExpectedResult& expected) {
    for (const auto& [rewrites, trust] :
         {std::pair{false, false}, std::pair{true, false}, std::pair{true, true}}) {
      SCOPED_TRACE(testing::Message() << "rewrites=" << rewrites << " trust=" << trust);
      system_parameters_.enable_experimental_query_rewrites = rewrites;
      system_parameters_.trust_unenforced_table_constraints = trust;
      sqlAndCompareResult(query, expected);
    }
  };
  sql("CREATE TABLE rw_line (k INT,v INT,received INT,committed INT);");
  sql("CREATE TABLE rw_dim (k INT NOT NULL, label TEXT, PRIMARY KEY(k));");
  sql("CREATE TABLE rw_match (k INT);");
  sql("INSERT INTO rw_dim VALUES (10,'A'), (20,'B'), (30,'C');");
  const auto query = [](const std::string& group,
                        const std::string& base,
                        const std::string& correlated_key,
                        bool filtered) {
    const auto correlation = "l." + correlated_key + "=f.k AND l.v<>f.v";
    return "SELECT " + group + ", COUNT(*) FROM rw_line f " + base + " WHERE " +
           (filtered ? "f.received>f.committed AND " : "") +
           "EXISTS (SELECT 1 FROM rw_line l WHERE " + correlation +
           ") AND "
           "NOT EXISTS (SELECT 1 FROM rw_line l WHERE " +
           correlation + " AND l.received>l.committed) GROUP BY " + group +
           " ORDER BY 1;";
  };
  const std::string dimension = "JOIN rw_dim d ON f.v=d.k";
  sql("INSERT INTO rw_line VALUES (1,10,5,2), (7,20,0,1);");
  check_counts(query("d.label", dimension, "committed", true), {{"A", i(1)}});
  sql("TRUNCATE TABLE rw_line;");
  sql("INSERT INTO rw_line VALUES (1,10,5,1), (1,10,6,1), (1,20,0,1);");
  sql("INSERT INTO rw_match VALUES (5);");
  check_counts(
      query("d.label", dimension + " JOIN rw_match x ON x.k=f.received", "k", true),
      {{"A", i(1)}});
  sql("TRUNCATE TABLE rw_line;");
  sql("INSERT INTO rw_line VALUES (1,10,0,30), (1,20,0,30);");
  check_counts(
      query("e.label", dimension + " JOIN rw_dim e ON e.k=f.committed", "k", false),
      {{"C", i(2)}});
}

TEST_F(JoinRewriteRowsTest, PairedExistsCountsOnlySurvivingCandidateRows) {
  checkPairedExistsCounts();
}

TEST_F(JoinRewriteRowsTest, PairedExistsCountsOnlySurvivingCandidateRowsOnGpu) {
  const auto old_mode = getExecuteMode();
  if (!setExecuteMode(TExecuteMode::GPU)) {
    GTEST_SKIP() << "GPU not available";
  }
  ScopeGuard restore =
      [&, whole = g_allow_cpu_retry, step = g_allow_query_step_cpu_retry] {
        g_allow_cpu_retry = whole;
        g_allow_query_step_cpu_retry = step;
        setExecuteMode(old_mode);
      };
  g_allow_cpu_retry = false;
  g_allow_query_step_cpu_retry = false;
  checkPairedExistsCounts();
}

TEST_F(JoinRewriteRowsTest, CountDistributionMatchesNativeCountWidth) {
  const bool old_union = g_enable_union;
  ScopeGuard restore_union = [&] { g_enable_union = old_union; };
  g_enable_union = true;
  const bool old_width = g_bigint_count;
  const auto old_rewrites = system_parameters_.enable_experimental_query_rewrites;
  const auto old_trust = system_parameters_.trust_unenforced_table_constraints;
  ScopeGuard restore = [&] {
    g_bigint_count = old_width;
    system_parameters_.enable_experimental_query_rewrites = old_rewrites;
    system_parameters_.trust_unenforced_table_constraints = old_trust;
  };
  sql("CREATE TABLE rw_parent (id INT NOT NULL, PRIMARY KEY(id));");
  sql("CREATE TABLE rw_child (id INT, pid INT, FOREIGN KEY(pid) REFERENCES "
      "rw_parent(id));");
  sql("INSERT INTO rw_parent VALUES (1), (2), (3), (4), (5), (6);");
  // Parent 3 has only NULL payloads; 5 and 6 have no eligible children.
  sql("INSERT INTO rw_child VALUES (10,1),(11,1),(12,2),(NULL,3),(13,4),(14,4),"
      "(-1,5),(15,NULL);");
  const std::string query =
      "SELECT n, COUNT(*) FROM (SELECT p.id, COUNT(c.id) AS n FROM rw_parent p "
      "LEFT JOIN rw_child c ON p.id=c.pid AND (c.id>=0 OR c.id IS NULL) "
      "GROUP BY p.id) ctr GROUP BY n ORDER BY n;";
  system_parameters_.trust_unenforced_table_constraints = true;
  for (const bool wide : {false, true, false}) {
    g_bigint_count = wide;
    for (const bool enabled : {false, true}) {
      SCOPED_TRACE(testing::Message() << "wide=" << wide << " rewrites=" << enabled);
      system_parameters_.enable_experimental_query_rewrites = enabled;
      TQueryResult explanation;
      sql(explanation, "EXPLAIN CALCITE " + query);
      const auto& plan = explanation.row_set.columns.at(0).data.str_col.at(0);
      EXPECT_EQ(enabled, plan.find("LogicalUnion") != std::string::npos) << plan;
      EXPECT_NE(enabled, plan.find("joinType=[left]") != std::string::npos) << plan;
      if (enabled && !wide) {
        EXPECT_NE(std::string::npos, plan.find("MAX(")) << plan;
        EXPECT_NE(std::string::npos, plan.find("left_count=[SUM(")) << plan;
      }
      TQueryResult result;
      sql(result, query);
      ASSERT_EQ(2U, result.row_set.row_desc.size());
      for (const auto& field : result.row_set.row_desc) {
        EXPECT_EQ(wide ? TDatumType::BIGINT : TDatumType::INT, field.col_type.type);
      }
      assertResultSetEqual({{i(0), i(3)}, {i(1), i(1)}, {i(2), i(2)}}, result);
    }
  }
}

TEST_F(JoinRewriteRowsTest, CountDistributionDoesNotRequireDisabledUnion) {
  const bool old_union = g_enable_union;
  ScopeGuard restore = [&] { g_enable_union = old_union; };
  g_enable_union = false;
  sql("CREATE TABLE rw_parent (k INT NOT NULL, PRIMARY KEY(k));");
  sql("CREATE TABLE rw_child (k INT, v INT, FOREIGN KEY(k) REFERENCES rw_parent(k));");
  sql("INSERT INTO rw_parent VALUES (1),(2),(3);");
  sql("INSERT INTO rw_child VALUES (1,1),(1,2),(1,3);");
  checkResults(
      "SELECT n, COUNT(*) FROM (SELECT p.k, COUNT(c.v) AS n FROM rw_parent p "
      "LEFT JOIN rw_child c ON p.k=c.k GROUP BY p.k) t GROUP BY n ORDER BY n",
      {{i(0), i(2)}, {i(3), i(1)}});
}

TEST_F(JoinRewriteRowsTest, CountDistributionKeepsCompositeForeignKeys) {
  const bool width = g_bigint_count;
  ScopeGuard restore = [&] { g_bigint_count = width; };
  const auto rewrites = system_parameters_.enable_experimental_query_rewrites;
  const auto trust = system_parameters_.trust_unenforced_table_constraints;
  ScopeGuard restore_options = [&] {
    system_parameters_.enable_experimental_query_rewrites = rewrites;
    system_parameters_.trust_unenforced_table_constraints = trust;
  };
  sql("CREATE TABLE rw_parent (a INT NOT NULL, b TEXT NOT NULL, PRIMARY KEY(a,b));");
  sql("CREATE TABLE rw_child (x INT ENCODING FIXED(16), y TEXT, payload INT NOT NULL, "
      "FOREIGN KEY(x,y) REFERENCES rw_parent(a,b));");
  const std::string query =
      "SELECT n, COUNT(*) FROM (SELECT p.b, p.a, COUNT(c.payload) AS n FROM "
      "rw_parent p LEFT JOIN rw_child c ON c.y=p.b AND c.x=p.a "
      "GROUP BY p.b,p.a) ctr GROUP BY n ORDER BY n;";
  system_parameters_.trust_unenforced_table_constraints = true;
  system_parameters_.enable_experimental_query_rewrites = true;
  for (const bool wide : {false, true}) {
    g_bigint_count = wide;
    checkResults(query, ExpectedResult{});
  }
  sql("INSERT INTO rw_parent VALUES (1,'A'),(1,'B'),(2,'C'),(3,'D');");
  for (const bool wide : {false, true}) {
    g_bigint_count = wide;
    checkResults(query, {{i(0), i(4)}});
  }
  // Without dictionary translation the first child would seed a spurious (2,A).
  sql("INSERT INTO rw_child VALUES (2,'C',10),(1,'A',10),(1,'A',10),"
      "(NULL,'D',10),(2,NULL,10);");
  for (const bool wide : {false, true}) {
    g_bigint_count = wide;
    TQueryResult explanation;
    sql(explanation, "EXPLAIN CALCITE " + query);
    const auto& plan = explanation.row_set.columns.at(0).data.str_col.at(0);
    EXPECT_NE(std::string::npos, plan.find("LogicalUnion")) << plan;
    checkResults(query, {{i(0), i(2)}, {i(1), i(1)}, {i(2), i(1)}});
  }
}

TEST_F(JoinRewriteRowsTest, CountDistinctKeepsBigintOutput) {
  auto rewrites = system_parameters_.enable_experimental_query_rewrites;
  const bool width = g_bigint_count;
  ScopeGuard restore = [&] {
    system_parameters_.enable_experimental_query_rewrites = rewrites;
    g_bigint_count = width;
  };
  sql("CREATE TABLE rw_null_counts (k INT, d DOUBLE);");
  sql("INSERT INTO rw_null_counts VALUES (1,NULL),(1,NULL),(2,NULL),(2,1.5),(2,1.5);");
  sql("CREATE TABLE rw_counts (k INT NOT NULL, d DOUBLE NOT NULL);");
  sql("INSERT INTO rw_counts VALUES (1,0.5), (1,1.5), (1,1.5), (2,2.5);");
  for (const bool wide : {false, true}) {
    g_bigint_count = wide;
    for (const bool enabled : {false, true}) {
      SCOPED_TRACE(testing::Message() << "wide=" << wide << " rewrites=" << enabled);
      system_parameters_.enable_experimental_query_rewrites = enabled;
      for (const auto query :
           {"SELECT COUNT(DISTINCT d) FROM rw_counts;",
            "SELECT k, COUNT(DISTINCT d) FROM rw_counts GROUP BY k ORDER BY k;"}) {
        TQueryResult explanation;
        sql(explanation, std::string("EXPLAIN CALCITE ") + query);
        const auto& plan = explanation.row_set.columns.at(0).data.str_col.at(0);
        EXPECT_NE(enabled, plan.find("COUNT(DISTINCT") != std::string::npos) << plan;
        if (enabled && !wide) {
          EXPECT_NE(std::string::npos, plan.find("SUM(")) << plan;
          EXPECT_EQ(std::string::npos, plan.find("COUNT(")) << plan;
        }
        TQueryResult result;
        sql(result, query);
        EXPECT_EQ(TDatumType::BIGINT, result.row_set.row_desc.back().col_type.type);
      }
      sqlAndCompareResult("SELECT COUNT(DISTINCT d) FROM rw_counts;", {{i(3)}});
      sqlAndCompareResult("SELECT COUNT(DISTINCT d) FROM rw_counts WHERE k>2;", {{i(0)}});
      sqlAndCompareResult("SELECT COUNT(DISTINCT d) FROM rw_null_counts WHERE k=1;",
                          {{i(0)}});
      sqlAndCompareResult(
          "SELECT k, COUNT(DISTINCT d) FROM rw_null_counts "
          "GROUP BY k ORDER BY k;",
          {{i(1), i(0)}, {i(2), i(1)}});
      sqlAndCompareResult(
          "SELECT k, COUNT(DISTINCT d) FROM rw_counts GROUP BY k ORDER BY k;",
          {{i(1), i(2)}, {i(2), i(1)}});
    }
  }
}

TEST_F(JoinRewriteRowsTest, ScalarMinimumDoesNotRequireWindowFunctions) {
  const bool windows = g_enable_window_functions;
  ScopeGuard restore = [&] { g_enable_window_functions = windows; };
  g_enable_window_functions = false;
  sql("CREATE TABLE rw_part (k INT NOT NULL, size_col INT, PRIMARY KEY(k));");
  sql("CREATE TABLE rw_supply (k INT NOT NULL, s INT NOT NULL, price INT);");
  sql("INSERT INTO rw_part VALUES (1,15), (2,15);");
  sql("INSERT INTO rw_supply VALUES (1,1,10), (1,2,20), (2,3,7);");
  checkResults(
      "SELECT s.k, s.s FROM rw_part p, rw_supply s WHERE p.k=s.k "
      "AND p.size_col=15 AND s.price=(SELECT MIN(m.price) FROM rw_supply m "
      "WHERE m.k=p.k) ORDER BY s.k;",
      {{i(1), i(1)}, {i(2), i(3)}});
}

class KeyRewriteExecutionTest : public JoinRewriteRowsTest {
 protected:
  void SetUp() override {
    TableConstraintTest::SetUp();
    for (const auto* dimension : {"kr_dim1", "kr_dim2"}) {
      sql("CREATE TABLE " + std::string(dimension) +
          " (k INT NOT NULL, x INT, CONSTRAINT " + dimension + "_pk PRIMARY KEY (k));");
      sql("INSERT INTO " + std::string(dimension) +
          " VALUES (1, 10), (2, 20), (3, 30), (4, 40), (5, 50);");
    }
    sql("CREATE TABLE kr_dim_duplicates (k INT NOT NULL, x INT);");
    sql("INSERT INTO kr_dim_duplicates VALUES (1, 10), (1, 10), (2, 20);");
    sql("CREATE TABLE kr_fact (f1 INT, f2 INT, amt INT);");
    sql("INSERT INTO kr_fact VALUES (1, 1, 5), (2, 2, 7), (2, 3, NULL), (3, 3, NULL), "
        "(4, 4, 9), (4, 1, 11), (5, 5, 2), (NULL, 1, 3), (1, 2, 4), (6, 1, 8), "
        "(3, 1, 1), (2, 5, 6);");
    sql("CREATE TABLE kr_a (a INT NOT NULL, a2 SMALLINT NOT NULL);");
    sql("INSERT INTO kr_a VALUES (1, 1), (2, 2), (3, 3), (3, 3), (4, 4), (5, 5);");
    sql("CREATE TABLE kr_b (b2 INT NOT NULL, b3 INT NOT NULL);");
    sql("INSERT INTO kr_b VALUES (2, 2), (3, 3), (3, 3), (9, 9);");
    sql("CREATE TABLE kr_c (b2 INT NOT NULL);");
    sql("CREATE TABLE kr_values (g INT NOT NULL, d DOUBLE NOT NULL, i INT NOT NULL);");
    sql("INSERT INTO kr_values VALUES (1, 0.0, 1), (1, -0.0, 1), (1, 1.5, 2), "
        "(1, 1.5, 2), (2, 2.5, 3), (2, 2.5, 3), (3, 7.0, 4);");
    sql("CREATE TABLE kr_items (pk INT, q INT);");
    sql("INSERT INTO kr_items VALUES (1, 1), (1, 10), (1, 20), (1, 30), (3, 5), (3, 50), "
        "(3, 2), (5, 7), (5, 70), (2, 1), (2, 100), (4, 4), (NULL, 9);");
    sql("CREATE TABLE kr_parts (pk INT NOT NULL, brand TEXT, CONSTRAINT kr_parts_pk "
        "PRIMARY KEY (pk));");
    sql("INSERT INTO kr_parts VALUES (1, 'B1'), (2, 'B2'), (3, 'B1'), (4, 'B2'), "
        "(5, 'B1'), (6, 'B2');");
  }
};

TEST_F(KeyRewriteExecutionTest, ScalarExtremaOverAntiJoinKeepsBothRewrites) {
  const auto saved = system_parameters_.enable_experimental_query_rewrites;
  ScopeGuard restore = [&] {
    system_parameters_.enable_experimental_query_rewrites = saved;
  };
  sql("INSERT INTO kr_a VALUES (5, 51), (1, 11), (-1, -10), (9, 91);");
  sql("INSERT INTO kr_b VALUES (-1, -1);");
  for (bool rewrites : {false, true}) {
    SCOPED_TRACE(rewrites);
    system_parameters_.enable_experimental_query_rewrites = rewrites;
    for (const std::string extrema : {"MAX", "MIN", "MAX"}) {
      SCOPED_TRACE(extrema);
      const auto query = "SELECT p.a2 FROM kr_a p INNER JOIN (SELECT " + extrema +
                         "(s.a) AS k FROM kr_a s WHERE s.a NOT IN "
                         "(SELECT b2 FROM kr_b)) d ON p.a=d.k ORDER BY p.a2;";
      TQueryResult result;
      sql(result, "EXPLAIN CALCITE " + query);
      const auto& plan = result.row_set.columns.at(0).data.str_col.at(0);
      ASSERT_EQ(rewrites, plan.find("joinType=[anti]") != std::string::npos) << plan;
      ASSERT_EQ(rewrites, plan.find("fetch=[1]") != std::string::npos) << plan;
      sqlAndCompareResult(query,
                          extrema == "MAX" ? ExpectedResult{{i(5)}, {i(51)}}
                                           : ExpectedResult{{i(1)}, {i(11)}});
    }
  }
}

TEST_F(KeyRewriteExecutionTest, TwoNotInPredicatesKeepProbeMultiplicity) {
  sql("INSERT INTO kr_c VALUES (1), (5), (5);");
  checkResults(
      "SELECT a FROM kr_a "
      "WHERE a NOT IN (SELECT b2 FROM kr_b WHERE b2 <> 3) "
      "AND a NOT IN (SELECT b2 FROM kr_c) ORDER BY a;",
      {{i(3)}, {i(3)}, {i(4)}});
}

TEST_F(KeyRewriteExecutionTest, NestedMarkerKeepsTheUnmatchedDomainKeys) {
  const std::string joined =
      " FROM kr_dim1 d LEFT JOIN "
      "(SELECT d2.k, m.marker FROM kr_dim1 d2 "
      " LEFT JOIN (SELECT b2, MIN(TRUE) AS marker FROM kr_b GROUP BY b2) m "
      " ON d2.k = m.b2) r ON d.k = r.k WHERE r.marker IS NULL ORDER BY d.k;";
  checkResults("SELECT d.k" + joined, {{i(1)}, {i(4)}, {i(5)}});
  checkResults("SELECT d.k, r.k" + joined, {{i(1), i(1)}, {i(4), i(4)}, {i(5), i(5)}});
}

TEST_F(KeyRewriteExecutionTest, KeyPreservingAggregateKeepsGroupSums) {
  checkResults(
      "SELECT a1.k, a1.x, SUM(amt) FROM kr_fact f JOIN kr_dim1 a1 ON f1=a1.k GROUP BY "
      "a1.k, a1.x ORDER BY 1",
      {{i(1), i(10), i(9)},
       {i(2), i(20), i(13)},
       {i(3), i(30), i(1)},
       {i(4), i(40), i(20)},
       {i(5), i(50), i(2)}});
  checkResults(
      "SELECT a1.k, a1.x, SUM(amt*2) FROM kr_fact f JOIN kr_dim1 a1 ON f1=a1.k GROUP BY "
      "a1.k, a1.x ORDER BY 1",
      {{i(1), i(10), i(18)},
       {i(2), i(20), i(26)},
       {i(3), i(30), i(2)},
       {i(4), i(40), i(40)},
       {i(5), i(50), i(4)}});
  checkResults(
      "SELECT a1.k, a1.x, SUM(amt) FROM kr_fact f JOIN kr_dim1 a1 ON f1=a1.k WHERE amt > "
      "3 GROUP BY a1.k, a1.x ORDER BY 1",
      {{i(1), i(10), i(9)}, {i(2), i(20), i(13)}, {i(4), i(40), i(20)}});
  checkResults(
      "SELECT a1.k, a1.x, a2.x, SUM(amt) FROM kr_fact f, kr_dim1 a1, kr_dim2 a2 WHERE "
      "f1=a1.k AND f2=a2.k GROUP BY a1.k, a1.x, a2.x ORDER BY 1,3",
      {{i(1), i(10), i(10), i(5)},
       {i(1), i(10), i(20), i(4)},
       {i(2), i(20), i(20), i(7)},
       {i(2), i(20), i(30), Null},
       {i(2), i(20), i(50), i(6)},
       {i(3), i(30), i(10), i(1)},
       {i(3), i(30), i(30), Null},
       {i(4), i(40), i(10), i(11)},
       {i(4), i(40), i(40), i(9)},
       {i(5), i(50), i(50), i(2)}});
  checkResults(
      "SELECT a1.k, a1.x, SUM(amt) FROM kr_fact f JOIN kr_dim1 a1 ON f1=a1.k WHERE "
      "f.f2=3 GROUP BY a1.k, a1.x ORDER BY 1",
      {{i(2), i(20), Null}, {i(3), i(30), Null}});
}

TEST_F(KeyRewriteExecutionTest, KeyPreservingAggregateRequiresUniqueDimension) {
  checkResults(
      "SELECT d.k, d.x, SUM(amt) FROM kr_fact f JOIN kr_dim_duplicates d ON f1 = d.k "
      "GROUP BY d.k, d.x ORDER BY 1",
      {{i(1), i(10), i(18)}, {i(2), i(20), i(13)}});
}

TEST_F(KeyRewriteExecutionTest, ContradictoryDimensionFilterProducesNoGroups) {
  for (const std::string predicate : {"d.k IS NULL", "d.k BETWEEN 5 AND 3"}) {
    SCOPED_TRACE(predicate);
    checkResults(
        "SELECT d.k, d.x, SUM(f.amt) FROM kr_dim1 d JOIN kr_fact f "
        "ON f.f1=d.k WHERE " +
            predicate + " GROUP BY d.k, d.x",
        ExpectedResult{});
  }
}

TEST_F(KeyRewriteExecutionTest, AggregateJoinReductionKeepsScalarSubqueryResults) {
  checkResults(
      "SELECT SUM(l.q) FROM kr_items l, kr_parts p WHERE p.pk = l.pk AND p.brand = 'B1' "
      "AND l.q < (SELECT 0.5 * AVG(l2.q) FROM kr_items l2 WHERE l2.pk = p.pk)",
      {{i(15)}});
  checkResults(
      "SELECT p.pk, l.q FROM kr_items l, kr_parts p WHERE p.pk = l.pk AND p.brand = 'B1' "
      "AND l.q = (SELECT MIN(l2.q) FROM kr_items l2 WHERE l2.pk = p.pk) ORDER BY 1,2",
      {{i(1), i(1)}, {i(3), i(2)}, {i(5), i(7)}});
  checkResults(
      "SELECT p.pk FROM kr_parts p WHERE p.brand='B1' AND p.pk IN (SELECT pk FROM "
      "kr_items GROUP BY pk HAVING SUM(q) > 20) ORDER BY 1",
      {{i(1)}, {i(3)}, {i(5)}});
}

TEST_F(KeyRewriteExecutionTest, DistinctAggregateJoinPruneOnlyDropsNonEmptyInputs) {
  checkResults(
      "SELECT DISTINCT a FROM kr_a, (SELECT COUNT(*) AS c FROM kr_b) s ORDER BY a",
      {{i(1)}, {i(2)}, {i(3)}, {i(4)}, {i(5)}});
  checkResults(
      "SELECT DISTINCT a FROM kr_a, (SELECT COUNT(*) AS c FROM kr_c) s ORDER BY a",
      {{i(1)}, {i(2)}, {i(3)}, {i(4)}, {i(5)}});
  checkResults("SELECT DISTINCT 1 FROM kr_a, (SELECT COUNT(*) AS c FROM kr_b) s",
               {{i(1)}});
  checkResults("SELECT DISTINCT 1 FROM kr_c, (SELECT COUNT(*) AS c FROM kr_b) s",
               ExpectedResult{});
  checkResults(
      "SELECT DISTINCT a FROM kr_a, (SELECT COUNT(*) AS c FROM kr_b WHERE b2 > 100) s "
      "WHERE c > 0 ORDER BY a",
      ExpectedResult{});
}

TEST_F(KeyRewriteExecutionTest, ExistenceCountKeepsDuplicateLeftRows) {
  checkResults(
      "SELECT a2, COUNT(*) FROM kr_a WHERE EXISTS (SELECT 1 FROM kr_b WHERE kr_b.b2 = "
      "kr_a.a) GROUP BY a2 ORDER BY a2",
      {{i(2), i(1)}, {i(3), i(2)}});
  checkResults(
      "SELECT a, COUNT(*) FROM kr_a WHERE a IN (SELECT b2 FROM kr_b) GROUP BY a ORDER BY "
      "a",
      {{i(2), i(1)}, {i(3), i(2)}});
  checkResults(
      "SELECT COUNT(*) FROM kr_b WHERE EXISTS (SELECT 1 FROM kr_a WHERE kr_a.a = "
      "kr_b.b2)",
      {{i(3)}});
}

TEST_F(KeyRewriteExecutionTest, NotInToAntiJoinKeepsNullFreeRows) {
  checkResults("SELECT a FROM kr_a WHERE a NOT IN (SELECT b2 FROM kr_b) ORDER BY a",
               {{i(1)}, {i(4)}, {i(5)}});
  checkResults(
      "SELECT a FROM kr_a WHERE a > 1 AND a NOT IN (SELECT b2 FROM kr_b) ORDER BY a",
      {{i(4)}, {i(5)}});
  checkResults("SELECT a2 FROM kr_a WHERE a NOT IN (SELECT b2 FROM kr_b) ORDER BY a2",
               {{i(1)}, {i(4)}, {i(5)}});
  checkResults(
      "SELECT a FROM kr_a WHERE a = 1 OR a NOT IN (SELECT b2 FROM kr_b) ORDER BY a",
      {{i(1)}, {i(4)}, {i(5)}});
}

TEST_F(JoinRewriteRowsTest, TrustedKeysetStarKeepsMatchingFactRows) {
  sql("CREATE TABLE rw_fact (f1 INT, f2 INT, f3 INT, f4 INT, f5 INT, amount INT);");
  sql("INSERT INTO rw_fact VALUES (1,1,1,1,1,5), (2,2,2,2,2,7), (1,2,1,2,1,11);");
  for (int i = 1; i <= 5; ++i) {
    const auto table = "rw_dimension" + std::to_string(i);
    sql("CREATE TABLE " + table + " (k INT NOT NULL, x INT, PRIMARY KEY (k));");
    sql("INSERT INTO " + table + " VALUES (1,20), (2,5);");
  }
  checkResults(
      "SELECT COUNT(*), SUM(f.amount) FROM rw_fact f, rw_dimension1 d1, "
      "rw_dimension2 d2, rw_dimension3 d3, rw_dimension4 d4, rw_dimension5 d5 "
      "WHERE f.f1=d1.k AND f.f2=d2.k AND f.f3=d3.k AND f.f4=d4.k "
      "AND f.f5=d5.k AND d1.x > 10",
      {{i(2), i(16)}});
}

TEST_F(JoinRewriteRowsTest, KeysetReductionCarriesUniqueDimensionPayload) {
  sql("CREATE TABLE rw_fact (f1 INT, f2 INT, f3 INT, f4 INT, f5 INT, amt INT);");
  sql("INSERT INTO rw_fact VALUES (1,1,1,1,1,5),(1,1,1,1,1,5),"
      "(1,2,1,2,1,11),(2,2,2,2,2,7);");
  for (int n : {1, 3, 4, 5}) {
    const auto name = "rw_d" + std::to_string(n);
    sql("CREATE TABLE " + name + " (k INT NOT NULL, x INT, PRIMARY KEY (k));");
    sql("INSERT INTO " + name + " VALUES (1,20),(2,5);");
  }
  const auto old_rewrites = system_parameters_.enable_experimental_query_rewrites;
  const auto old_trust = system_parameters_.trust_unenforced_table_constraints;
  ScopeGuard restore = [&] {
    system_parameters_.enable_experimental_query_rewrites = old_rewrites;
    system_parameters_.trust_unenforced_table_constraints = old_trust;
  };
  for (const std::string shape : {"primary", "duplicate", "unencoded"}) {
    SCOPED_TRACE(shape);
    const bool unique = shape != "duplicate";
    const bool dictionary = shape != "unencoded";
    sql(std::string("CREATE TABLE rw_d2 (price DOUBLE, k INT NOT NULL, label TEXT") +
        (dictionary ? " ENCODING DICT(32)" : " ENCODING NONE") +
        (unique ? ", PRIMARY KEY (k));" : ");"));
    sql("INSERT INTO rw_d2 VALUES (1.5,1,'red'),(NULL,2,'blue');");
    ExpectedResult expected{
        {i(5), 1.5, "red"}, {i(5), 1.5, "red"}, {i(11), Null, "blue"}};
    if (!unique) {
      sql("INSERT INTO rw_d2 VALUES (1.5,1,'red');");
      expected.insert(expected.begin(), 2, expected.front());
    }
    const std::string query =
        "SELECT f.amt,d2.price,d2.label FROM rw_fact f,rw_d1 d1,rw_d2 d2,rw_d3 d3,"
        "rw_d4 d4,rw_d5 d5 WHERE f.f1=d1.k AND f.f2=d2.k AND f.f3=d3.k "
        "AND f.f4=d4.k AND f.f5=d5.k AND d1.x>10 ORDER BY 1,2,3;";
    for (bool enabled : {false, true}) {
      SCOPED_TRACE(enabled);
      system_parameters_.enable_experimental_query_rewrites = enabled;
      system_parameters_.trust_unenforced_table_constraints = enabled;
      TQueryResult explain;
      sql(explain, "EXPLAIN CALCITE " + query);
      const auto& plan = explain.row_set.columns.at(0).data.str_col.at(0);
      const auto leads_join = [&](const std::string& table, const std::string& type) {
        std::istringstream lines(plan);
        std::string line, previous;
        while (std::getline(lines, line)) {
          if (previous.find("joinType=[" + type + "]") != std::string::npos &&
              line.find("LogicalTableScan(") != std::string::npos &&
              line.find(", " + table + "]])") != std::string::npos) {
            return true;
          }
          previous = line;
        }
        return false;
      };
      const bool reduced = enabled && unique && dictionary;
      ASSERT_TRUE(leads_join("rw_fact", "inner")) << plan;
      ASSERT_EQ(reduced, leads_join("rw_d2", "semi")) << plan;
      ASSERT_EQ(reduced, plan.find("price=[ANY_VALUE(") != std::string::npos) << plan;
      ASSERT_EQ(reduced, plan.find("label=[ANY_VALUE(") != std::string::npos) << plan;
      if (dictionary) {
        sqlAndCompareResult(query, expected);
      }
    }
    sql("DROP TABLE rw_d2;");
  }
}

TEST_F(JoinRewriteRowsTest, KeysetDrivingInputKeepsDuplicateRows) {
  sql("CREATE TABLE rw_seed (k INT NOT NULL, x INT, PRIMARY KEY (k));");
  sql("INSERT INTO rw_seed VALUES (1,20), (2,5);");
  for (int i = 1; i <= 5; ++i) {
    const auto table = "rw_bag" + std::to_string(i);
    sql("CREATE TABLE " + table + " (k INT NOT NULL, x INT);");
    sql("INSERT INTO " + table + " VALUES (1,1), (2,5);");
    sql("INSERT INTO " + table + " VALUES (1,1);");
  }
  // Each of the five non-unique inputs contributes two matching rows.
  checkResults(
      "SELECT COUNT(*) FROM rw_seed s, rw_bag1 a, rw_bag2 b, rw_bag3 c, "
      "rw_bag4 d, rw_bag5 e WHERE s.k=a.k AND a.k=b.k AND b.k=c.k "
      "AND c.k=d.k AND d.k=e.k AND s.x>10",
      {{i(32)}});
}

TEST_F(JoinRewriteRowsTest, TrustedKeysetChainKeepsBothEndpoints) {
  for (int i = 1; i <= 6; ++i) {
    const auto table = "rw_link" + std::to_string(i);
    sql("CREATE TABLE " + table + " (a INT NOT NULL, b INT, PRIMARY KEY (a));");
    sql("INSERT INTO " + table + " VALUES (" + std::to_string(i) + "," +
        std::to_string(i - 1) + ");");
  }
  checkResults(
      "SELECT t1.a, t6.a FROM rw_link1 t1, rw_link2 t2, rw_link3 t3, "
      "rw_link4 t4, rw_link5 t5, rw_link6 t6 WHERE t1.a=1 AND t2.b=t1.a "
      "AND t3.b=t2.a AND t4.b=t3.a AND t5.b=t4.a AND t6.b=t5.a",
      {{i(1), i(6)}});
}

TEST_F(JoinRewriteRowsTest, NotInKeepsUnmatchedFloatingPointKeys) {
  sql("CREATE TABLE rw_probe (d DOUBLE NOT NULL);");
  sql("CREATE TABLE rw_build (d DOUBLE NOT NULL);");
  sql("INSERT INTO rw_probe VALUES (0.5), (1.5), (5000.5);");
  sql("INSERT INTO rw_build VALUES (0.5), (1.5), (2.5);");
  const std::string query =
      "SELECT d FROM rw_probe WHERE d NOT IN (SELECT d FROM rw_build)";
  checkResults(query, {{double(5000.5)}});
  sql("INSERT INTO rw_build SELECT CAST(s AS DOUBLE) + 0.5 "
      "FROM TABLE(generate_series(3, 1999)) AS t(s);");
  checkResults(query, {{double(5000.5)}});
  checkResults(
      "SELECT /*+ g_disable_loop_join */ d FROM rw_probe WHERE d NOT IN "
      "(SELECT d FROM rw_build)",
      {{double(5000.5)}});
}

TEST_F(JoinRewriteRowsTest, NotInLoopEmitsUnmatchedProbeRowsOnce) {
  sql("CREATE TABLE rw_bool_probe (id INT NOT NULL, k BOOLEAN NOT NULL);");
  sql("CREATE TABLE rw_bool_build (k BOOLEAN NOT NULL);");
  sql("INSERT INTO rw_bool_probe VALUES (1, TRUE), (2, FALSE), (3, FALSE);");
  sql("INSERT INTO rw_bool_build VALUES (TRUE), (TRUE);");
  checkResults(
      "SELECT id FROM rw_bool_probe WHERE k NOT IN "
      "(SELECT DISTINCT k FROM rw_bool_build) ORDER BY id",
      {{i(2)}, {i(3)}});
}

TEST_F(JoinRewriteRowsTest, NotInIgnoresOnlyDeletedBuildCandidates) {
  sql("CREATE TABLE rw_del_probe (k INT NOT NULL);");
  sql("CREATE TABLE rw_del_build (k INT NOT NULL, marker INT NOT NULL);");
  sql("INSERT INTO rw_del_probe VALUES (1), (2), (3), (3), (4);");
  sql("INSERT INTO rw_del_build VALUES (1,0), (1,1), (2,0), (4,1), (4,0);");
  sql("DELETE FROM rw_del_build WHERE marker = 0;");
  checkResults(
      "SELECT k FROM rw_del_probe WHERE k NOT IN (SELECT k FROM rw_del_build) "
      "ORDER BY k",
      {{i(2)}, {i(3)}, {i(3)}});
}

TEST_F(JoinRewriteRowsTest, NotInUsesOrderedFloatingEquality) {
  sql("CREATE TABLE rw_fp_probe (id INT NOT NULL, k DOUBLE NOT NULL);");
  sql("CREATE TABLE rw_fp_build (k DOUBLE NOT NULL);");
  const auto inf = std::numeric_limits<double>::infinity();
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  TColumn ids, probes, build;
  ids.data.int_col = {1, 2, 3, 4, 5, 6};
  probes.data.real_col = {-0.0, nan, inf, -inf, 1.0, std::nextafter(1.0, inf)};
  build.data.real_col = {0.0, 0.0, nan, -inf, 1.0};
  ids.nulls.resize(ids.data.int_col.size(), false);
  probes.nulls.resize(probes.data.real_col.size(), false);
  build.nulls.resize(build.data.real_col.size(), false);
  const auto [handler, session] = getDbHandlerAndSessionId();
  handler->load_table_binary_columnar(session, "rw_fp_probe", {ids, probes}, {});
  handler->load_table_binary_columnar(session, "rw_fp_build", {build}, {});
  checkResults(
      "SELECT id FROM rw_fp_probe WHERE k NOT IN "
      "(SELECT k FROM rw_fp_build) ORDER BY id",
      {{i(2)}, {i(3)}, {i(6)}});
}

TEST_F(JoinRewriteRowsTest, NotInPreservesTheValidatedFloatingComparisonType) {
  sql("CREATE TABLE rw_mix_probe (id INT NOT NULL, w BIGINT NOT NULL, d DOUBLE NOT "
      "NULL);");
  sql("CREATE TABLE rw_mix_build (w BIGINT NOT NULL, f FLOAT NOT NULL, d DOUBLE NOT "
      "NULL);");
  sql("INSERT INTO rw_mix_probe VALUES (1, 9007199254740992, 1.0), "
      "(2, 9007199254740993, 1.0000000000000002), (3, 9007199254740994, 2.0), "
      "(4, 4, 9007199254740992.0);");
  sql("INSERT INTO rw_mix_build VALUES (9007199254740993, 1.0, 9007199254740992.0);");
  const auto previous = system_parameters_.enable_experimental_query_rewrites;
  ScopeGuard restore = [&] {
    system_parameters_.enable_experimental_query_rewrites = previous;
  };
  for (const auto& [condition, expected] :
       std::vector<std::pair<std::string, ExpectedResult>>{
           {"w NOT IN (SELECT d FROM rw_mix_build)", {{i(3)}, {i(4)}}},
           {"d NOT IN (SELECT w FROM rw_mix_build)", {{i(1)}, {i(2)}, {i(3)}}},
           {"d NOT IN (SELECT f FROM rw_mix_build)", {{i(3)}, {i(4)}}}}) {
    const auto query = "SELECT id FROM rw_mix_probe WHERE " + condition + " ORDER BY id";
    checkResults(query, expected);
    system_parameters_.enable_experimental_query_rewrites = true;
    TQueryResult plan;
    sql(plan, "EXPLAIN CALCITE " + query);
    EXPECT_NE(std::string::npos,
              plan.row_set.columns.at(0).data.str_col.at(0).find("joinType=[anti]"));
  }
}

TEST_F(JoinRewriteRowsTest, StackedNotInBindsEachBuildToItsOwnProbeKey) {
  sql("CREATE TABLE rw_stack_probe (a INT NOT NULL, b INT NOT NULL, payload INT NOT "
      "NULL);");
  sql("CREATE TABLE rw_stack_a (k INT NOT NULL);");
  sql("CREATE TABLE rw_stack_b (k INT NOT NULL);");
  sql("INSERT INTO rw_stack_probe VALUES (11,101,1), (12,102,2), (13,103,3), "
      "(13,103,3), (14,104,4);");
  sql("INSERT INTO rw_stack_a VALUES (11), (19);");
  sql("INSERT INTO rw_stack_b VALUES (102), (102), (107);");
  const std::string a = "a NOT IN (SELECT k FROM rw_stack_a)";
  const std::string b = "b NOT IN (SELECT k FROM rw_stack_b)";
  const auto previous = system_parameters_.enable_experimental_query_rewrites;
  ScopeGuard restore = [&] {
    system_parameters_.enable_experimental_query_rewrites = previous;
  };
  for (const auto& [predicate, expected] :
       std::vector<std::pair<std::string, ExpectedResult>>{
           {a + " AND " + b, {{i(3)}, {i(3)}, {i(4)}}},
           {b + " AND " + a, {{i(3)}, {i(3)}, {i(4)}}},
           {"b NOT IN (SELECT k FROM rw_stack_a) AND a NOT IN (SELECT k FROM rw_stack_b)",
            {{i(1)}, {i(2)}, {i(3)}, {i(3)}, {i(4)}}}}) {
    const auto query =
        "SELECT payload FROM rw_stack_probe WHERE " + predicate + " ORDER BY payload";
    checkResults(query, expected);
    system_parameters_.enable_experimental_query_rewrites = true;
    TQueryResult result;
    sql(result, "EXPLAIN CALCITE " + query);
    const auto& plan = result.row_set.columns.at(0).data.str_col.at(0);
    const auto first = plan.find("joinType=[anti]");
    ASSERT_NE(first, std::string::npos) << plan;
    EXPECT_NE(plan.find("joinType=[anti]", first + 1), std::string::npos) << plan;
  }
}

TEST_F(JoinRewriteRowsTest, NotInKeepsNullableAndEmptyTruthTable) {
  sql("CREATE TABLE rw_nullable_probe (k INT);");
  sql("CREATE TABLE rw_nullable_build (k INT);");
  sql("INSERT INTO rw_nullable_probe VALUES (NULL), (1), (1), (2);");
  const std::string query =
      "SELECT k FROM rw_nullable_probe WHERE k NOT IN "
      "(SELECT k FROM rw_nullable_build) ORDER BY k NULLS FIRST";
  checkResults(query, {{Null}, {i(1)}, {i(1)}, {i(2)}});
  sql("INSERT INTO rw_nullable_build VALUES (2), (2);");
  checkResults(query, {{i(1)}, {i(1)}});
  sql("INSERT INTO rw_nullable_build VALUES (NULL), (9), (11);");
  checkResults(query, ExpectedResult{});
  checkResults(
      "SELECT k, k IN (SELECT k FROM rw_nullable_build), "
      "k NOT IN (SELECT k FROM rw_nullable_build) FROM rw_nullable_probe "
      "ORDER BY k NULLS FIRST",
      {{Null, Null, Null}, {i(1), Null, Null}, {i(1), Null, Null}, {i(2), i(1), i(0)}});
}

TEST_F(JoinRewriteRowsTest, NotInHashesNonNullDatesAndDecimals) {
  sql("CREATE TABLE rw_typed_probe (id INT NOT NULL, d DATE NOT NULL, "
      "n DECIMAL(12,2) NOT NULL);");
  sql("CREATE TABLE rw_typed_build (d DATE NOT NULL, n DECIMAL(12,2) NOT NULL);");
  sql("INSERT INTO rw_typed_probe VALUES (1,'2024-01-01',1.25), (2,'2024-01-02',2.50), "
      "(3,'2024-01-02',2.50);");
  sql("INSERT INTO rw_typed_build VALUES ('2024-01-01',1.25), ('2024-01-01',1.25);");
  const auto previous = system_parameters_.enable_experimental_query_rewrites;
  ScopeGuard restore = [&] {
    system_parameters_.enable_experimental_query_rewrites = previous;
  };
  for (const std::string key : {"d", "n"}) {
    const auto query = "SELECT /*+ g_disable_loop_join */ id FROM rw_typed_probe WHERE " +
                       key + " NOT IN (SELECT " + key +
                       " FROM rw_typed_build) ORDER BY id";
    checkResults(query, {{i(2)}, {i(3)}});
    system_parameters_.enable_experimental_query_rewrites = true;
    TQueryResult plan;
    sql(plan, "EXPLAIN CALCITE " + query);
    EXPECT_NE(std::string::npos,
              plan.row_set.columns.at(0).data.str_col.at(0).find("joinType=[anti]"));
  }
}

TEST_F(JoinRewriteRowsTest, NotInComparesValuesAcrossStringDictionaries) {
  sql("CREATE TABLE rw_text_probe (k TEXT NOT NULL ENCODING DICT(32));");
  sql("CREATE TABLE rw_text_build (k TEXT NOT NULL ENCODING DICT(32));");
  sql("INSERT INTO rw_text_probe VALUES ('red'), ('blue'), ('blue'), ('green');");
  sql("INSERT INTO rw_text_build VALUES ('green'), ('red'), ('red');");
  const std::string query =
      "SELECT k FROM rw_text_probe WHERE k NOT IN (SELECT k FROM rw_text_build)";
  checkResults(query, {{"blue"}, {"blue"}});
  const auto previous = system_parameters_.enable_experimental_query_rewrites;
  ScopeGuard restore = [&] {
    system_parameters_.enable_experimental_query_rewrites = previous;
  };
  system_parameters_.enable_experimental_query_rewrites = true;
  TQueryResult plan;
  sql(plan, "EXPLAIN CALCITE " + query);
  EXPECT_NE(std::string::npos,
            plan.row_set.columns.at(0).data.str_col.at(0).find("joinType=[anti]"));
}

TEST_F(KeyRewriteExecutionTest, NotInKeepsFilteredAndEmptyKeysetSemantics) {
  checkResults(
      "SELECT a FROM kr_a WHERE a > 2 AND a NOT IN "
      "(SELECT b2 FROM kr_c) ORDER BY a",
      {{i(3)}, {i(3)}, {i(4)}, {i(5)}});
  checkResults("SELECT COUNT(*) FROM kr_c WHERE b2 NOT IN (SELECT a FROM kr_a)",
               {{i(0)}});
  checkResults("SELECT b2 FROM kr_c WHERE b2 NOT IN (SELECT a FROM kr_a)",
               ExpectedResult{});
  checkResults(
      "SELECT a FROM kr_a WHERE a NOT IN (SELECT b2 FROM kr_b "
      "WHERE b3 BETWEEN 1 AND 4) ORDER BY a",
      {{i(1)}, {i(4)}, {i(5)}});
  for (const std::string subquery :
       {"SELECT DISTINCT b2 FROM kr_b WHERE b3 BETWEEN 2 AND 1",
        "SELECT b2 FROM kr_b WHERE b3 BETWEEN 2 AND 1",
        "SELECT DISTINCT b2 FROM kr_b WHERE b3 > 100"}) {
    SCOPED_TRACE(subquery);
    checkResults("SELECT a FROM kr_a WHERE a NOT IN (" + subquery + ") ORDER BY a",
                 {{i(1)}, {i(2)}, {i(3)}, {i(3)}, {i(4)}, {i(5)}});
  }
}

TEST_F(KeyRewriteExecutionTest, SingleCountDistinctKeepsCounts) {
  checkResults("SELECT g, COUNT(DISTINCT d) FROM kr_values GROUP BY g ORDER BY g",
               {{i(1), i(2)}, {i(2), i(1)}, {i(3), i(1)}});
  checkResults("SELECT g, COUNT(DISTINCT i) FROM kr_values GROUP BY g ORDER BY g",
               {{i(1), i(2)}, {i(2), i(1)}, {i(3), i(1)}});
  checkResults("SELECT COUNT(DISTINCT d) FROM kr_values", {{i(4)}});
  checkResults("SELECT g, COUNT(DISTINCT d) FROM kr_values WHERE g > 100 GROUP BY g",
               ExpectedResult{});
  checkResults("SELECT COUNT(DISTINCT d) FROM kr_values WHERE g > 100", {{i(0)}});
}

TEST_F(TableConstraintTest, ScalarMaxAndMinJoinsReturnTheirOwnExtremum) {
  const auto previous_rewrites = system_parameters_.enable_experimental_query_rewrites;
  ScopeGuard restore = [&] {
    system_parameters_.enable_experimental_query_rewrites = previous_rewrites;
  };
  sql("CREATE TABLE extrema_items (id INT, x INT);");
  sql("INSERT INTO extrema_items VALUES (1, 5), (2, 5), (3, 7), (4, NULL), (5, 2);");
  sql("CREATE TABLE extrema_values (v INT);");
  sql("INSERT INTO extrema_values VALUES (5), (5), (2), (NULL), (4);");

  const std::string max_query =
      "SELECT t.id FROM extrema_items t JOIN (SELECT MAX(v) AS m FROM extrema_values) a "
      "ON t.x = a.m ORDER BY 1";
  const std::string min_query =
      "SELECT t.id FROM extrema_items t JOIN (SELECT MIN(v) AS m FROM extrema_values) a "
      "ON a.m = t.x ORDER BY 1";
  const auto check_extrema = [&](const ExpectedResult& max_ids,
                                 const ExpectedResult& min_ids) {
    for (const bool rewrites : {false, true}) {
      SCOPED_TRACE(rewrites);
      system_parameters_.enable_experimental_query_rewrites = rewrites;
      sqlAndCompareResult(max_query, max_ids);
      sqlAndCompareResult(min_query, min_ids);
      sqlAndCompareResult(max_query, max_ids);
    }
  };
  check_extrema({{i(1)}, {i(2)}}, {{i(5)}});
  sql("TRUNCATE TABLE extrema_values;");
  check_extrema({}, {});
  sql("INSERT INTO extrema_values VALUES (NULL), (NULL);");
  check_extrema({}, {});
}

class ExtremaRewriteExecutionTest : public JoinRewriteRowsTest {
 protected:
  void SetUp() override {
    TableConstraintTest::SetUp();
    sql("CREATE TABLE xr_li (ok INT, sk INT, pk INT, r INT, c INT);");
    sql("INSERT INTO xr_li VALUES (1, 1, 1, 2, 1), (1, 2, 1, 1, 2), (2, 1, 2, 3, 1), (2, "
        "1, 3, 3, 1), (3, 1, 1, 2, 1), (3, 2, 2, 2, 1), (3, 3, 3, 1, 2), (4, 1, 1, 5, "
        "1), (4, NULL, 1, 5, 1), (5, 2, 2, 1, 1), (5, 3, 2, 1, 1), (6, 1, 1, 2, 1), "
        "(NULL, 1, 1, 2, 1), (7, 1, 1, 2, 1), (7, 2, 1, 2, 1), (7, 2, 2, 2, 1);");
    sql("CREATE TABLE xr_sup (sk INT NOT NULL, nk INT, CONSTRAINT xr_sup_pk PRIMARY KEY "
        "(sk));");
    sql("INSERT INTO xr_sup VALUES (1, 10), (2, 10), (3, 20), (4, 30);");
    sql("CREATE TABLE xr_flags (pk INT NOT NULL, flag INT, CONSTRAINT xr_flags_pk "
        "PRIMARY KEY (pk));");
    sql("INSERT INTO xr_flags VALUES (1, 1), (2, 0), (3, 1);");
    sql("CREATE TABLE xr_orders (o_orderkey INT NOT NULL, o_status INT, CONSTRAINT "
        "xr_orders_pk PRIMARY KEY (o_orderkey));");
    sql("INSERT INTO xr_orders VALUES (1, 1), (2, 1), (3, 0), (4, 1), (5, 1), (7, 1);");
    sql("CREATE TABLE xr_items (id INT, x INT);");
    sql("INSERT INTO xr_items VALUES (1, 5), (2, 5), (3, 7), (4, NULL), (5, 2);");
    sql("CREATE TABLE xr_values (v INT);");
    sql("INSERT INTO xr_values VALUES (5), (5), (2), (NULL), (4);");
    sql("CREATE TABLE xr_nulls (v INT);");
    sql("INSERT INTO xr_nulls VALUES (NULL), (NULL);");
    sql("CREATE TABLE xr_empty (v INT);");
    sql("CREATE TABLE xr_ps (pk INT, sk INT, qty INT, cost INT, junk INT);");
    sql("INSERT INTO xr_ps VALUES (1, 1, 10, 1, 0), (1, 2, 3, 1, 0), (2, 1, 8, 2, 0), "
        "(2, 1, 8, 3, 0), (3, 2, NULL, 1, 0), (3, 3, 20, 5, 0), (4, 4, 1, 1, 0);");
    sql("CREATE TABLE xr_lines (pk INT, sk INT, q INT);");
    sql("INSERT INTO xr_lines VALUES (1, 1, 4), (1, 1, 6), (1, 2, 8), (2, 1, 2), (2, 1, "
        "NULL), (3, 3, 10), (3, 3, 10), (3, 2, NULL);");
    sql("CREATE TABLE xr_parts (pk INT, nm INT);");
    sql("INSERT INTO xr_parts VALUES (1, 1), (2, 1), (3, 0), (4, 1);");
    sql("CREATE TABLE xr_fact (k INT, v INT, x INT);");
    sql("INSERT INTO xr_fact VALUES (1, 5, 100), (1, 6, 101), (2, 3, 102), (2, 3, 103), "
        "(3, 9, 104), (NULL, 5, 105), (1, 5, 106);");
    sql("CREATE TABLE xr_dim (k INT NOT NULL, p INT, CONSTRAINT xr_dim_pk PRIMARY KEY "
        "(k));");
    sql("INSERT INTO xr_dim VALUES (1, 15), (2, 15), (3, 20);");
    sql("CREATE TABLE xr_src (g INT, m INT);");
    sql("INSERT INTO xr_src VALUES (1, 5), (1, 7), (2, 3), (2, 3), (2, 4), (3, 9), (3, "
        "NULL), (4, 1);");
    sql("CREATE TABLE xr_extra (k INT NOT NULL, q INT, CONSTRAINT xr_extra_pk PRIMARY "
        "KEY (k));");
    sql("INSERT INTO xr_extra VALUES (100, 7), (101, 8), (102, 9), (103, 9), (104, 1), "
        "(106, 2), (105, 3);");
  }
};

TEST_F(ExtremaRewriteExecutionTest, DifferentValueKeepsExistsResults) {
  checkResults(
      "SELECT l1.ok, l1.sk FROM xr_li l1 WHERE EXISTS (SELECT 1 FROM xr_li l2 WHERE "
      "l2.ok=l1.ok AND l2.sk<>l1.sk) ORDER BY 1,2",
      {{i(1), i(1)},
       {i(1), i(2)},
       {i(3), i(1)},
       {i(3), i(2)},
       {i(3), i(3)},
       {i(5), i(2)},
       {i(5), i(3)},
       {i(7), i(1)},
       {i(7), i(2)},
       {i(7), i(2)}});
  checkResults(
      "SELECT l1.ok FROM xr_li l1 WHERE l1.r>l1.c AND EXISTS (SELECT 1 FROM xr_li l2 "
      "WHERE l2.ok=l1.ok AND l2.sk<>l1.sk) ORDER BY 1",
      {{i(1)}, {i(3)}, {i(3)}, {i(7)}, {i(7)}, {i(7)}});
  checkResults(
      "SELECT l1.sk FROM xr_li l1 JOIN xr_orders ON o_orderkey=l1.ok WHERE o_status=1 "
      "AND EXISTS (SELECT 1 FROM xr_li l2 WHERE l2.ok=l1.ok AND l2.sk<>l1.sk) ORDER BY 1",
      {{i(1)}, {i(1)}, {i(2)}, {i(2)}, {i(2)}, {i(2)}, {i(3)}});
  checkResults(
      "SELECT l1.ok FROM xr_li l1 WHERE EXISTS (SELECT 1 FROM xr_li l2 WHERE l2.ok=l1.ok "
      "AND l2.sk<>l1.sk AND l2.r>l1.c) ORDER BY 1",
      {{i(3)}, {i(3)}, {i(7)}, {i(7)}, {i(7)}});
  checkResults(
      "SELECT l1.ok FROM xr_li l1 WHERE EXISTS (SELECT 1 FROM xr_li l2 WHERE l2.ok=l1.ok "
      "AND l2.c=l1.c AND l2.sk<>l1.sk) ORDER BY 1",
      {{i(3)}, {i(3)}, {i(5)}, {i(5)}, {i(7)}, {i(7)}, {i(7)}});
  checkResults(
      "SELECT l1.ok, l1.sk FROM xr_li l1 JOIN (SELECT p.ok, p.sk, MIN(1) m FROM xr_li p "
      "JOIN xr_li d ON p.ok=d.ok AND p.sk<>d.sk WHERE p.r>p.c GROUP BY p.ok, p.sk) e ON "
      "l1.ok=e.ok AND l1.sk=e.sk ORDER BY 1,2",
      {{i(1), i(1)},
       {i(3), i(1)},
       {i(3), i(2)},
       {i(7), i(1)},
       {i(7), i(2)},
       {i(7), i(2)}});
  checkResults(
      "SELECT b.ok, b.sk FROM xr_li a JOIN xr_li b ON a.pk=b.pk AND a.r=b.r WHERE "
      "a.r>a.c AND EXISTS (SELECT 1 FROM xr_li d WHERE d.ok=b.ok AND d.sk<>b.sk) ORDER "
      "BY 1,2",
      {{i(1), i(1)}, {i(1), i(1)}, {i(1), i(1)}, {i(1), i(1)}, {i(1), i(1)}, {i(1), i(1)},
       {i(3), i(1)}, {i(3), i(1)}, {i(3), i(1)}, {i(3), i(1)}, {i(3), i(1)}, {i(3), i(1)},
       {i(3), i(2)}, {i(3), i(2)}, {i(7), i(1)}, {i(7), i(1)}, {i(7), i(1)}, {i(7), i(1)},
       {i(7), i(1)}, {i(7), i(1)}, {i(7), i(2)}, {i(7), i(2)}, {i(7), i(2)}, {i(7), i(2)},
       {i(7), i(2)}, {i(7), i(2)}, {i(7), i(2)}, {i(7), i(2)}});
}

TEST_F(ExtremaRewriteExecutionTest, PairedDifferentValueKeepsCounts) {
  checkResults(
      "SELECT l1.ok, COUNT(*) FROM xr_li l1 WHERE l1.r>l1.c AND EXISTS (SELECT 1 FROM "
      "xr_li l2 WHERE l2.ok=l1.ok AND l2.sk<>l1.sk) AND NOT EXISTS (SELECT 1 FROM xr_li "
      "l3 WHERE l3.ok=l1.ok AND l3.sk<>l1.sk AND l3.r>l3.c) GROUP BY l1.ok ORDER BY 1",
      {{i(1), i(1)}});
  checkResults(
      "SELECT l1.ok, COUNT(*) FROM xr_li l1 WHERE EXISTS (SELECT 1 FROM xr_li l2 WHERE "
      "l2.ok=l1.ok AND l2.sk<>l1.sk) AND NOT EXISTS (SELECT 1 FROM xr_li l3 WHERE "
      "l3.ok=l1.ok AND l3.sk<>l1.sk AND l3.r>l3.c) GROUP BY l1.ok ORDER BY 1",
      {{i(1), i(1)}, {i(5), i(2)}});
  checkResults(
      "SELECT s.nk, COUNT(*) FROM xr_li l1 JOIN xr_sup s ON s.sk=l1.sk WHERE l1.r>l1.c "
      "AND EXISTS (SELECT 1 FROM xr_li l2 WHERE l2.ok=l1.ok AND l2.sk<>l1.sk) AND NOT "
      "EXISTS (SELECT 1 FROM xr_li l3 WHERE l3.ok=l1.ok AND l3.sk<>l1.sk AND l3.r>l3.c) "
      "GROUP BY s.nk ORDER BY 1",
      {{i(10), i(1)}});
  checkResults(
      "SELECT s.nk, COUNT(*) FROM xr_li l1 JOIN xr_sup s ON s.sk=l1.sk WHERE l1.r>l1.c "
      "AND l1.c=1 AND EXISTS (SELECT 1 FROM xr_li l2 WHERE l2.ok=l1.ok AND l2.sk<>l1.sk) "
      "AND NOT EXISTS (SELECT 1 FROM xr_li l3 WHERE l3.ok=l1.ok AND l3.sk<>l1.sk AND "
      "l3.r>l3.c) GROUP BY s.nk ORDER BY 1",
      {{i(10), i(1)}});
  checkResults(
      "SELECT s.nk, COUNT(*) FROM xr_li l1 JOIN xr_sup s ON s.sk=l1.sk JOIN xr_flags p "
      "ON p.pk=l1.pk AND p.flag=1 WHERE l1.r>l1.c AND EXISTS (SELECT 1 FROM xr_li l2 "
      "WHERE l2.ok=l1.ok AND l2.sk<>l1.sk) AND NOT EXISTS (SELECT 1 FROM xr_li l3 WHERE "
      "l3.ok=l1.ok AND l3.sk<>l1.sk AND l3.r>l3.c) GROUP BY s.nk ORDER BY 1",
      {{i(10), i(1)}});
  checkResults(
      "SELECT s.nk, COUNT(*) FROM xr_li l1 JOIN xr_sup s ON s.sk=l1.sk JOIN xr_orders o "
      "ON o.o_orderkey=l1.ok AND o.o_status=1 WHERE l1.r>l1.c AND EXISTS (SELECT 1 FROM "
      "xr_li l2 WHERE l2.ok=l1.ok AND l2.sk<>l1.sk) AND NOT EXISTS (SELECT 1 FROM xr_li "
      "l3 WHERE l3.ok=l1.ok AND l3.sk<>l1.sk AND l3.r>l3.c) GROUP BY s.nk ORDER BY 1",
      {{i(10), i(1)}});
  checkResults(
      "SELECT l1.ok, COUNT(*) FROM xr_li l1 WHERE EXISTS (SELECT 1 FROM xr_li l2 WHERE "
      "l2.ok=l1.ok AND l2.sk<>l1.sk) AND NOT EXISTS (SELECT 1 FROM xr_li l3 WHERE "
      "l3.ok=l1.ok AND l3.sk<>l1.sk AND l3.r>l1.c) GROUP BY l1.ok ORDER BY 1",
      {{i(1), i(2)}, {i(3), i(1)}, {i(5), i(2)}});
  checkResults(
      "SELECT l1.ok, COUNT(*) FROM xr_li l1 WHERE EXISTS (SELECT 1 FROM xr_li l2 WHERE "
      "l2.ok=l1.ok AND l2.sk<>l1.sk) AND NOT EXISTS (SELECT 1 FROM xr_li l3 WHERE "
      "l3.ok=l1.ok AND l3.sk<>l1.sk) GROUP BY l1.ok ORDER BY 1",
      ExpectedResult{});
  checkResults(
      "SELECT l1.ok, COUNT(*) FROM xr_li l1 WHERE EXISTS (SELECT 1 FROM xr_li l2 WHERE "
      "l2.ok=l1.ok AND l2.sk<>l1.sk) AND NOT EXISTS (SELECT 1 FROM xr_li l3 WHERE "
      "l3.ok=l1.ok AND l3.pk<>l1.pk AND l3.r>l3.c) GROUP BY l1.ok ORDER BY 1",
      {{i(1), i(2)}, {i(5), i(2)}});
}

TEST_F(ExtremaRewriteExecutionTest, PayloadRulesKeepAggregateJoinResults) {
  checkResults(
      "SELECT DISTINCT ps.sk FROM xr_ps ps JOIN xr_parts p ON ps.pk=p.pk JOIN (SELECT "
      "pk,sk,MIN(q) m FROM xr_lines GROUP BY pk,sk) a ON ps.pk=a.pk AND ps.sk=a.sk WHERE "
      "ps.qty > a.m ORDER BY 1",
      {{i(1)}, {i(3)}});
  checkResults(
      "SELECT ps.sk FROM xr_ps ps JOIN xr_parts p ON ps.pk=p.pk JOIN (SELECT "
      "pk,sk,MAX(q) m FROM xr_lines GROUP BY pk,sk) a ON ps.pk=a.pk AND ps.sk=a.sk WHERE "
      "ps.qty > a.m AND p.nm=1 GROUP BY ps.sk ORDER BY 1",
      {{i(1)}});
  checkResults(
      "SELECT sk FROM xr_ps WHERE qty > (SELECT 0.5*SUM(q) FROM xr_lines WHERE "
      "xr_lines.pk=xr_ps.pk AND xr_lines.sk=xr_ps.sk) GROUP BY sk ORDER BY 1",
      {{i(1)}, {i(3)}});
  checkResults(
      "SELECT ps.sk, COUNT(*) FROM xr_ps ps JOIN xr_parts p ON ps.pk=p.pk JOIN (SELECT "
      "pk,sk,MIN(q) m FROM xr_lines GROUP BY pk,sk) a ON ps.pk=a.pk AND ps.sk=a.sk WHERE "
      "ps.qty > a.m GROUP BY ps.sk ORDER BY 1",
      {{i(1), i(3)}, {i(3), i(1)}});
  checkResults(
      "SELECT f.x, d.p FROM xr_fact f JOIN xr_dim d ON f.k=d.k JOIN (SELECT g, MIN(m) mm "
      "FROM xr_src GROUP BY g) a ON d.k=a.g AND f.v=a.mm ORDER BY 1",
      {{i(100), i(15)},
       {i(102), i(15)},
       {i(103), i(15)},
       {i(104), i(20)},
       {i(106), i(15)}});
  checkResults(
      "SELECT f.x FROM xr_fact f JOIN xr_dim d ON f.k=d.k JOIN (SELECT g, MIN(m) mm FROM "
      "xr_src GROUP BY g) a ON a.g=d.k AND f.v=a.mm WHERE d.p=15 ORDER BY 1",
      {{i(100)}, {i(102)}, {i(103)}, {i(106)}});
  checkResults(
      "SELECT f.x, d.p, e.q FROM xr_fact f JOIN xr_extra e ON f.x=e.k JOIN xr_dim d ON "
      "f.k=d.k JOIN (SELECT g, MAX(m) mm FROM xr_src GROUP BY g) a ON a.g=d.k AND "
      "f.v=a.mm ORDER BY 1",
      {{i(104), i(20), i(1)}});
  checkResults(
      "SELECT f.x FROM xr_fact f JOIN xr_dim d ON f.k=d.k JOIN (SELECT g, MIN(m) mm FROM "
      "xr_src GROUP BY g) a ON a.g=d.k AND f.v=a.mm AND d.p=a.mm ORDER BY 1",
      ExpectedResult{});
}

TEST_F(ExtremaRewriteExecutionTest, ScalarMaxJoinKeepsTiesAndNulls) {
  checkResults(
      "SELECT t.id FROM xr_items t JOIN (SELECT MAX(v) AS m FROM xr_values) a ON t.x=a.m "
      "ORDER BY 1",
      {{i(1)}, {i(2)}});
  checkResults(
      "SELECT t.id FROM xr_items t JOIN (SELECT MAX(v) AS m FROM xr_empty) a ON t.x=a.m "
      "ORDER BY 1",
      ExpectedResult{});
  checkResults(
      "SELECT t.id FROM xr_items t JOIN (SELECT MAX(v) AS m FROM xr_nulls) a ON t.x=a.m "
      "ORDER BY 1",
      ExpectedResult{});
  checkResults(
      "SELECT t.id FROM xr_items t JOIN (SELECT MAX(v) AS m FROM xr_values WHERE v<5) a "
      "ON t.x=a.m ORDER BY 1",
      ExpectedResult{});
  checkResults(
      "SELECT id FROM xr_items WHERE x = (SELECT MAX(v) FROM xr_values) ORDER BY 1",
      {{i(1)}, {i(2)}});
  checkResults(
      "SELECT t.id, a.m FROM xr_items t LEFT JOIN (SELECT MAX(v) AS m FROM xr_values) a "
      "ON t.x=a.m ORDER BY 1",
      {{i(1), i(5)}, {i(2), i(5)}, {i(3), Null}, {i(4), Null}, {i(5), Null}});
  checkResults(
      "SELECT t.id FROM xr_items t JOIN (SELECT MAX(v) AS m, MIN(v) AS n FROM xr_values) "
      "a ON t.x=a.m ORDER BY 1",
      {{i(1)}, {i(2)}});
}

class OuterJoinRewriteExecutionTest : public JoinRewriteRowsTest {
 protected:
  void SetUp() override {
    TableConstraintTest::SetUp();
    sql("CREATE TABLE oj_l (id INT, k INT, v INT);");
    sql("INSERT INTO oj_l VALUES (1, 1, 5), (2, 1, 6), (3, 2, 7), (NULL, 3, 8);");
    sql("CREATE TABLE oj_o (id INT, x INT, y INT);");
    sql("INSERT INTO oj_o VALUES (1, 10, 1), (1, NULL, 2), (3, -5, 3), (NULL, 4, 4);");
    sql("CREATE TABLE oj_c (k INT, v INT);");
    sql("INSERT INTO oj_c VALUES (1, 10), (1, 11), (2, 20), (3, 30), (NULL, 40);");
    sql("CREATE TABLE oj_ord (k INT, w INT);");
    sql("INSERT INTO oj_ord VALUES (1, 100), (1, 101), (1, 102), (NULL, 200), (5, 500);");
    sql("CREATE TABLE oj_cpk (k INT NOT NULL, v INT, CONSTRAINT oj_cpk_pk PRIMARY KEY "
        "(k));");
    sql("INSERT INTO oj_cpk VALUES (1, 10), (2, 20), (3, 30);");
    sql("CREATE TABLE oj_c2 (a INT, b INT);");
    sql("INSERT INTO oj_c2 VALUES (1, 1), (1, 2), (2, 1), (NULL, 1);");
    sql("CREATE TABLE oj_o2 (a INT, b INT);");
    sql("INSERT INTO oj_o2 VALUES (1, 1), (1, 1), (2, 2), (NULL, 1);");
  }
};

TEST_F(OuterJoinRewriteExecutionTest, StrengthReductionKeepsFilteredAggregateGroups) {
  checkResults(
      "SELECT l.k, SUM(o.x) FROM oj_l l LEFT JOIN oj_o o ON l.id=o.id GROUP BY l.k "
      "HAVING SUM(o.x) > 0 ORDER BY 1 NULLS FIRST",
      {{i(1), i(10)}});
  checkResults(
      "SELECT l.id, MAX(o.x) FROM oj_l l LEFT JOIN oj_o o ON l.id=o.id GROUP BY l.id "
      "HAVING MAX(o.x) IS NOT NULL ORDER BY 1 NULLS FIRST",
      {{i(1), i(10)}, {i(3), i(-5)}});
  checkResults(
      "SELECT id FROM (SELECT l.id, AVG(o.x) a FROM oj_l l LEFT JOIN oj_o o ON l.id=o.id "
      "GROUP BY l.id) t WHERE a >= 1 AND id > 0 ORDER BY 1 NULLS FIRST",
      {{i(1)}});
  checkResults(
      "SELECT * FROM (SELECT l.id, MIN(CAST(o.x AS BIGINT)) m FROM oj_l l LEFT JOIN oj_o "
      "o ON l.id=o.id GROUP BY l.id) t WHERE m < 100 ORDER BY 1 NULLS FIRST",
      {{i(1), i(10)}, {i(3), i(-5)}});
  checkResults(
      "SELECT l.id, SUM(o.x), MAX(o.y) FROM oj_l l LEFT JOIN oj_o o ON l.id=o.id GROUP "
      "BY l.id HAVING NOT (SUM(o.x) IS NULL) ORDER BY 1 NULLS FIRST",
      {{i(1), i(10), i(2)}, {i(3), i(-5), i(3)}});
  checkResults(
      "SELECT l.id, COUNT(o.x) FROM oj_l l LEFT JOIN oj_o o ON l.id=o.id GROUP BY l.id "
      "HAVING COUNT(o.x) > 0 ORDER BY 1 NULLS FIRST",
      {{i(1), i(1)}, {i(3), i(1)}});
  checkResults(
      "SELECT l.id, SUM(o.x) FROM oj_l l LEFT JOIN oj_o o ON l.id=o.id GROUP BY l.id "
      "HAVING SUM(o.x) > 0 OR l.id > 1 ORDER BY 1 NULLS FIRST",
      {{i(1), i(10)}, {i(2), Null}, {i(3), i(-5)}});
  checkResults(
      "SELECT l.id, SUM(l.v) FROM oj_l l LEFT JOIN oj_o o ON l.id=o.id GROUP BY l.id "
      "HAVING SUM(l.v) > 0 ORDER BY 1 NULLS FIRST",
      {{Null, i(8)}, {i(1), i(10)}, {i(2), i(6)}, {i(3), i(7)}});
}

TEST_F(OuterJoinRewriteExecutionTest, AntiJoinKeepsNotExistsResults) {
  checkResults(
      "SELECT c.k, c.v FROM oj_c c WHERE NOT EXISTS (SELECT 1 FROM oj_ord o WHERE o.k = "
      "c.k) ORDER BY 1 NULLS FIRST, 2 NULLS FIRST",
      {{Null, i(40)}, {i(2), i(20)}, {i(3), i(30)}});
  checkResults(
      "SELECT COUNT(*) FROM oj_c c LEFT JOIN (SELECT k, MIN(TRUE) AS m FROM oj_ord GROUP "
      "BY k) x ON c.k = x.k WHERE x.m IS NULL",
      {{i(3)}});
  checkResults(
      "SELECT * FROM oj_c2 c WHERE NOT EXISTS (SELECT 1 FROM oj_o2 o WHERE o.a = c.a AND "
      "o.b = c.b) ORDER BY 1 NULLS FIRST, 2 NULLS FIRST",
      {{Null, i(1)}, {i(1), i(2)}, {i(2), i(1)}});
  checkResults(
      "SELECT k FROM oj_c c WHERE NOT EXISTS (SELECT 1 FROM oj_ord o WHERE o.k = c.k AND "
      "o.w > 100) ORDER BY 1 NULLS FIRST",
      {{Null}, {i(2)}, {i(3)}});
  checkResults(
      "SELECT COUNT(*), SUM(v) FROM oj_c c WHERE NOT EXISTS (SELECT 1 FROM oj_ord o "
      "WHERE o.k = c.k)",
      {{i(3), i(90)}});
  checkResults(
      "SELECT c.k FROM oj_c c LEFT JOIN (SELECT k, COUNT(*) AS n FROM oj_ord GROUP BY k) "
      "x ON c.k = x.k WHERE x.n IS NULL ORDER BY 1 NULLS FIRST",
      {{Null}, {i(2)}, {i(3)}});
  checkResults(
      "SELECT c.k FROM oj_c c WHERE EXISTS (SELECT 1 FROM oj_ord o WHERE o.k = c.k) "
      "ORDER BY 1 NULLS FIRST",
      {{i(1)}, {i(1)}});
  checkResults(
      "SELECT c.k, c.v FROM oj_c c LEFT JOIN (SELECT k, MIN(TRUE) AS m FROM oj_ord GROUP "
      "BY k) x ON c.k = x.k AND c.v < 11 WHERE x.m IS NULL ORDER BY 1 NULLS FIRST, 2 "
      "NULLS FIRST",
      {{Null, i(40)}, {i(1), i(11)}, {i(2), i(20)}, {i(3), i(30)}});
  checkResults(
      "SELECT c.k FROM oj_c c LEFT JOIN (SELECT k, MIN(TRUE) AS m FROM oj_ord GROUP BY "
      "k) x ON c.k = x.k WHERE x.m IS NULL OR c.v = 10 ORDER BY 1 NULLS FIRST",
      {{Null}, {i(1)}, {i(2)}, {i(3)}});
}

TEST_F(OuterJoinRewriteExecutionTest, NotInWithNullableSubqueryReturnsNoRows) {
  checkResults(
      "SELECT k FROM oj_c WHERE k NOT IN (SELECT k FROM oj_ord) ORDER BY 1 NULLS FIRST",
      ExpectedResult{});
}

class ForeignKeyReferenceColumnsTest
    : public TableConstraintTest,
      public testing::WithParamInterface<std::tuple<bool, bool>> {};

TEST_P(ForeignKeyReferenceColumnsTest, RequiresExplicitColumnsBeforeCatalogMutation) {
  const auto [alter, named] = GetParam();
  sql("CREATE TABLE reference_columns_parent (id INT, PRIMARY KEY(id));");
  if (alter) {
    sql("CREATE TABLE reference_columns_child (id INT);");
  }
  const auto& catalog = getCatalog();
  const auto td = catalog.getMetadataForTable("reference_columns_child", false);
  const auto original_keys = td ? td->keyMetainfo : std::string{};
  const auto statement = [=](const std::string& reference_columns) {
    return std::string(alter ? "ALTER TABLE reference_columns_child ADD "
                             : "CREATE TABLE reference_columns_child (id INT, ") +
           (named ? "CONSTRAINT fk " : "") +
           "FOREIGN KEY(id) REFERENCES reference_columns_parent" + reference_columns +
           (alter ? ";" : ");");
  };
  for (const auto reference_columns : {"", "()"}) {
    SCOPED_TRACE(statement(reference_columns));
    queryAndAssertPartialException(statement(reference_columns),
                                   "SQL Error: Encountered");
    EXPECT_EQ(td, catalog.getMetadataForTable("reference_columns_child", false));
    if (td) {
      EXPECT_EQ(original_keys, td->keyMetainfo);
    }
  }

  sql(statement("(id)"));
  const auto child = catalog.getMetadataForTable("reference_columns_child", false);
  ASSERT_NE(nullptr, child);
  const auto constraints = catalog.getTableConstraints(child);
  ASSERT_EQ(size_t(1), constraints.size());
  ASSERT_TRUE(constraints.front().foreign_key_reference);
  EXPECT_EQ((std::vector<std::string>{"id"}),
            constraints.front().foreign_key_reference->column_names);
  sql("INSERT INTO reference_columns_child VALUES(7);");
  sqlAndCompareResult("SELECT id FROM reference_columns_child;", {{i(7)}});
}

INSTANTIATE_TEST_SUITE_P(CreateAndAlter,
                         ForeignKeyReferenceColumnsTest,
                         testing::Combine(testing::Bool(), testing::Bool()));

class ConstraintColumnTypeTest
    : public TableConstraintTest,
      public testing::WithParamInterface<std::tuple<bool, std::string, std::string>> {};

TEST_P(ConstraintColumnTypeTest, RejectsNonScalarKeysBeforeCatalogMutation) {
  const auto& [alter, type, key] = GetParam();
  const auto columns = "id INT NOT NULL, bad " + type + (alter ? " NOT NULL" : "");
  const auto constraint = "CONSTRAINT invalid_key " + key + "(id, bad)";
  if (alter) {
    sql("CREATE TABLE key_type_test (" + columns + ");");
  }
  const auto& catalog = getCatalog();
  const auto td = catalog.getMetadataForTable("key_type_test", false);
  const auto original_keys = td ? td->keyMetainfo : std::string{};
  std::map<std::string, SQLTypeInfo> original_types;
  if (td) {
    for (const auto cd :
         catalog.getAllColumnMetadataForTable(td->tableId, true, true, true)) {
      original_types.emplace(cd->columnName, cd->columnType);
    }
  }

  queryAndAssertPartialException(
      alter ? "ALTER TABLE key_type_test ADD " + constraint + ";"
            : "CREATE TABLE key_type_test (" + columns + ", " + constraint + ");",
      "which is not supported in a table constraint");
  ASSERT_EQ(td, catalog.getMetadataForTable("key_type_test", false));
  if (td) {
    ASSERT_EQ(original_keys, td->keyMetainfo);
    for (const auto& [name, column_type] : original_types) {
      EXPECT_EQ(column_type, catalog.getMetadataForColumn(td->tableId, name)->columnType);
    }
  } else {
    sql("CREATE TABLE key_type_test (" + columns + ");");
  }
  sql("ALTER TABLE key_type_test ADD CONSTRAINT valid_key " + key + "(id);");
  EXPECT_EQ(
      size_t(1),
      catalog.getTableConstraints(catalog.getMetadataForTable("key_type_test", false))
          .size());
  sqlAndCompareResult("SELECT COUNT(*) FROM key_type_test;", {{i(0)}});
}

INSTANTIATE_TEST_SUITE_P(CreateAndAlter,
                         ConstraintColumnTypeTest,
                         testing::Combine(testing::Bool(),
                                          testing::Values("INT[]",
                                                          "INT[2]",
                                                          "TEXT[]",
                                                          "POINT",
                                                          "MULTIPOINT",
                                                          "LINESTRING",
                                                          "MULTILINESTRING",
                                                          "POLYGON",
                                                          "MULTIPOLYGON",
                                                          "GEOMETRY(POINT, 4326)"),
                                          testing::Values("PRIMARY KEY", "UNIQUE")));

class ForeignKeyColumnTypeTest
    : public TableConstraintTest,
      public testing::WithParamInterface<std::tuple<bool, bool, std::string>> {};

TEST_P(ForeignKeyColumnTypeTest, RejectsNonScalarSourceAndReferencedColumns) {
  const auto& [alter, bad_reference, type] = GetParam();
  sql("CREATE TABLE key_type_parent (k " + (bad_reference ? type : "INT") + ");");
  auto parent = const_cast<TableDescriptor*>(
      getCatalog().getMetadataForTable("key_type_parent", false));
  const auto original_keys = parent->keyMetainfo;
  ScopeGuard restore_metadata = [&] { parent->keyMetainfo = original_keys; };
  if (bad_reference) {
    // Model a non-scalar key accepted before column-type validation was added.
    Catalog_Namespace::TableConstraint legacy_key;
    legacy_key.type = Catalog_Namespace::TableConstraintType::Unique;
    legacy_key.name = "legacy_key";
    legacy_key.column_names = {"k"};
    parent->keyMetainfo = Catalog_Namespace::append_table_constraint_to_key_metainfo(
        parent->keyMetainfo, legacy_key);
  } else {
    sql("ALTER TABLE key_type_parent ADD CONSTRAINT parent_key UNIQUE(k);");
  }

  const auto columns = "k " + (bad_reference ? std::string("INT") : type);
  if (alter) {
    sql("CREATE TABLE key_type_child (" + columns + ");");
  }
  const auto child = getCatalog().getMetadataForTable("key_type_child", false);
  const auto child_keys = child ? child->keyMetainfo : std::string{};
  const std::string constraint =
      "CONSTRAINT child_fk FOREIGN KEY(k) REFERENCES key_type_parent(k)";
  const auto message = "Column " +
                       std::string(bad_reference ? "key_type_parent" : "key_type_child") +
                       ".k has type ";
  queryAndAssertPartialException(
      alter ? "ALTER TABLE key_type_child ADD " + constraint + ";"
            : "CREATE TABLE key_type_child (" + columns + ", " + constraint + ");",
      message);
  ASSERT_EQ(child, getCatalog().getMetadataForTable("key_type_child", false));
  if (child) {
    EXPECT_EQ(child_keys, child->keyMetainfo);
  }
}

INSTANTIATE_TEST_SUITE_P(CreateAndAlter,
                         ForeignKeyColumnTypeTest,
                         testing::Combine(testing::Bool(),
                                          testing::Bool(),
                                          testing::Values("INT[]", "POINT")));

class ScalarConstraintColumnTypeTest
    : public TableConstraintTest,
      public testing::WithParamInterface<std::tuple<bool, std::string>> {};

TEST_P(ScalarConstraintColumnTypeTest, KeepsScalarKeysAndUnconstrainedNonScalarColumns) {
  const auto& [alter, column] = GetParam();
  const auto columns = "id INT NOT NULL, k " + column + ", a INT[], g POINT";
  const std::string keys =
      "CONSTRAINT parent_pk PRIMARY KEY(id, k), CONSTRAINT parent_uq UNIQUE(k, id)";
  if (alter) {
    sql("CREATE TABLE scalar_key_parent (" + columns + ");");
    sql("ALTER TABLE scalar_key_parent ADD CONSTRAINT parent_pk PRIMARY KEY(id, k);");
    sql("ALTER TABLE scalar_key_parent ADD CONSTRAINT parent_uq UNIQUE(k, id);");
  } else {
    sql("CREATE TABLE scalar_key_parent (" + columns + ", " + keys + ");");
  }
  const std::string reference =
      "CONSTRAINT child_fk FOREIGN KEY(k, id) REFERENCES scalar_key_parent(k, id)";
  if (alter) {
    sql("CREATE TABLE scalar_key_child (" + columns + ");");
    sql("ALTER TABLE scalar_key_child ADD " + reference + ";");
  } else {
    sql("CREATE TABLE scalar_key_child (" + columns + ", " + reference + ");");
  }
  const auto& catalog = getCatalog();
  const auto parent = catalog.getMetadataForTable("scalar_key_parent", false);
  const auto child = catalog.getMetadataForTable("scalar_key_child", false);
  ASSERT_NE(nullptr, parent);
  ASSERT_NE(nullptr, child);
  EXPECT_EQ(size_t(2), catalog.getTableConstraints(parent).size());
  const auto child_keys = catalog.getTableConstraints(child);
  ASSERT_EQ(size_t(1), child_keys.size());
  ASSERT_TRUE(child_keys.front().foreign_key_reference);
  EXPECT_EQ((std::vector<std::string>{"k", "id"}),
            child_keys.front().foreign_key_reference->column_names);
  EXPECT_FALSE(
      catalog.getMetadataForColumn(parent->tableId, "a")->columnType.get_notnull());
  EXPECT_FALSE(
      catalog.getMetadataForColumn(parent->tableId, "g")->columnType.get_notnull());
  sqlAndCompareResult("SELECT COUNT(*) FROM scalar_key_child;", {{i(0)}});
}

INSTANTIATE_TEST_SUITE_P(
    CreateAndAlter,
    ScalarConstraintColumnTypeTest,
    testing::Combine(testing::Bool(),
                     testing::Values("BOOLEAN NOT NULL",
                                     "TINYINT NOT NULL",
                                     "SMALLINT NOT NULL",
                                     "INT NOT NULL",
                                     "BIGINT NOT NULL",
                                     "DECIMAL(12, 2) NOT NULL",
                                     "FLOAT NOT NULL",
                                     "DOUBLE NOT NULL",
                                     "DATE NOT NULL",
                                     "TIME NOT NULL",
                                     "TIMESTAMP NOT NULL",
                                     "TEXT NOT NULL ENCODING DICT(32)",
                                     "TEXT NOT NULL ENCODING NONE")));

class TableConstraintJsonTest : public TableConstraintTest,
                                public testing::WithParamInterface<bool> {
 protected:
  void executeConstraint(const rapidjson::Value& constraint) {
    // Bypass Calcite's grammar to exercise malformed native DDL payloads too.
    auto document = json_utils::read_from_string(
        GetParam() ? R"({"payload":{"command":"CREATE_TABLE",
                         "name":"constraint_json_child","elements":[
                         {"type":"SQL_COLUMN_DECLARATION","name":"a","sqltype":"INTEGER","nullable":false},
                         {"type":"SQL_COLUMN_DECLARATION","name":"b","sqltype":"INTEGER","nullable":false}]}})"
                   : R"({"payload":{"command":"ALTER_TABLE","alterType":"ADD_CONSTRAINT",
                         "tableName":"constraint_json_child","constraintData":[]}})");
    auto& allocator = document.GetAllocator();
    rapidjson::Value element(constraint, allocator);
    element.AddMember("type", "SQL_COLUMN_CONSTRAINT", allocator);
    document["payload"][GetParam() ? "elements" : "constraintData"].PushBack(element,
                                                                             allocator);
    const auto serialized = json_utils::write_to_string(document);
    const auto [handler, session_id] = getDbHandlerAndSessionId();
    const auto session = std::make_shared<Catalog_Namespace::SessionInfo>(
        handler->get_session_copy(session_id));
    if (GetParam()) {
      Parser::execute_stmt_for_json(serialized, session, false);
    } else {
      DdlCommandExecutor(serialized, session).execute(false);
    }
  }
};

TEST_P(TableConstraintJsonTest, DecodesNamedAndUnnamedCompositeKeys) {
  sql("CREATE TABLE constraint_json_parent (x INT, y INT, UNIQUE(y, x));");
  const auto& catalog = getCatalog();
  for (const auto type : {Catalog_Namespace::TableConstraintType::PrimaryKey,
                          Catalog_Namespace::TableConstraintType::Unique,
                          Catalog_Namespace::TableConstraintType::ForeignKey}) {
    for (const auto name : {"absent", "null", "named"}) {
      SCOPED_TRACE(Catalog_Namespace::table_constraint_type_to_string(type));
      SCOPED_TRACE(name);
      auto constraint = json_utils::read_from_string(R"({"columns":["b","a"]})");
      auto& allocator = constraint.GetAllocator();
      // Exercise case-insensitive type decoding without normalizing identifiers.
      json_utils::add_value_to_object(
          constraint,
          boost::to_lower_copy(Catalog_Namespace::table_constraint_type_to_string(type)),
          "constraintType",
          allocator);
      if (std::string(name) == "null") {
        constraint.AddMember("name", rapidjson::Value(), allocator);
      } else if (std::string(name) == "named") {
        constraint.AddMember("name", "MixedCaseKey", allocator);
      }
      if (type == Catalog_Namespace::TableConstraintType::ForeignKey) {
        auto references = json_utils::read_from_string(
            R"({"table":"constraint_json_parent","columns":["y","x"]})");
        constraint.AddMember(
            "references", rapidjson::Value(references, allocator), allocator);
      }
      if (!GetParam()) {
        sql("CREATE TABLE constraint_json_child (a INT NOT NULL, b INT NOT NULL);");
      }
      ASSERT_NO_THROW(executeConstraint(constraint));
      const auto td = catalog.getMetadataForTable("constraint_json_child", false);
      ASSERT_NE(nullptr, td);
      const auto constraints = catalog.getTableConstraints(td);
      ASSERT_EQ(size_t(1), constraints.size());
      const auto& actual = constraints.front();
      EXPECT_EQ(type, actual.type);
      EXPECT_EQ((std::vector<std::string>{"b", "a"}), actual.column_names);
      ASSERT_TRUE(actual.name);
      EXPECT_FALSE(actual.name->empty());
      if (std::string(name) == "named") {
        EXPECT_EQ("MixedCaseKey", *actual.name);
      }
      EXPECT_FALSE(actual.enforced);
      if (type == Catalog_Namespace::TableConstraintType::ForeignKey) {
        ASSERT_TRUE(actual.foreign_key_reference);
        EXPECT_EQ("constraint_json_parent", actual.foreign_key_reference->table_name);
        EXPECT_EQ((std::vector<std::string>{"y", "x"}),
                  actual.foreign_key_reference->column_names);
      } else {
        EXPECT_FALSE(actual.foreign_key_reference);
      }
      sql("DROP TABLE constraint_json_child;");
    }
  }
}

TEST_P(TableConstraintJsonTest, RejectsMalformedKeysWithoutCatalogMutation) {
  sql("CREATE TABLE p (x INT, UNIQUE(x));");
  if (!GetParam()) {
    sql("CREATE TABLE constraint_json_child (a INT, b INT);");
  }
  const auto& catalog = getCatalog();
  const auto td = catalog.getMetadataForTable("constraint_json_child", false);
  const auto original_keys = td ? td->keyMetainfo : std::string{};
  for (
      const auto payload :
      {R"({"columns":["a"]})",
       R"({"constraintType":1,"columns":["a"]})",
       R"({"constraintType":"CHECK","columns":["a"]})",
       R"({"constraintType":"UNIQUE"})",
       R"({"constraintType":"UNIQUE","columns":null})",
       R"({"constraintType":"UNIQUE","columns":"a"})",
       R"({"constraintType":"UNIQUE","columns":["a",1]})",
       R"({"constraintType":"UNIQUE","columns":["a"],"name":1})",
       R"({"constraintType":"FOREIGN KEY","columns":["a"]})",
       R"({"constraintType":"FOREIGN KEY","columns":["a"],"references":null})",
       R"({"constraintType":"FOREIGN KEY","columns":["a"],"references":[]})",
       R"({"constraintType":"FOREIGN KEY","columns":["a"],"references":{"columns":["x"]}})",
       R"({"constraintType":"FOREIGN KEY","columns":["a"],"references":{"table":1,"columns":["x"]}})",
       R"({"constraintType":"FOREIGN KEY","columns":["a"],"references":{"table":"p"}})",
       R"({"constraintType":"FOREIGN KEY","columns":["a"],"references":{"table":"p","columns":null}})",
       R"({"constraintType":"FOREIGN KEY","columns":["a"],"references":{"table":"p","columns":"x"}})",
       R"({"constraintType":"FOREIGN KEY","columns":["a"],"references":{"table":"p","columns":[1]}})"}) {
    SCOPED_TRACE(payload);
    const auto constraint = json_utils::read_from_string(payload);
    EXPECT_THROW(executeConstraint(constraint), std::runtime_error);
    EXPECT_EQ(td, catalog.getMetadataForTable("constraint_json_child", false));
    if (td) {
      EXPECT_EQ(original_keys, td->keyMetainfo);
    }
  }
  const auto valid =
      json_utils::read_from_string(R"({"constraintType":"UNIQUE","columns":["a"]})");
  ASSERT_NO_THROW(executeConstraint(valid));
  const auto valid_td = catalog.getMetadataForTable("constraint_json_child", false);
  ASSERT_NE(nullptr, valid_td);
  EXPECT_EQ(size_t(1), catalog.getTableConstraints(valid_td).size());
  sql("INSERT INTO constraint_json_child VALUES (1, 2);");
  sqlAndCompareResult("SELECT a, b FROM constraint_json_child;", {{i(1), i(2)}});
}

INSTANTIATE_TEST_SUITE_P(CreateAndAlter, TableConstraintJsonTest, testing::Bool());

class AlterAddColumnConstraintTest
    : public TableConstraintTest,
      public testing::WithParamInterface<std::tuple<bool, std::string>> {};

TEST_P(AlterAddColumnConstraintTest, RejectsNonColumnElementsBeforeMutation) {
  const auto& [parenthesized, definition] = GetParam();
  const auto column_list = [parenthesized](const std::string& elements) {
    return parenthesized ? "(" + elements + ")" : elements;
  };
  sql("CREATE TABLE constraint_review_parent (id INT NOT NULL, PRIMARY KEY(id));");
  sql("CREATE TABLE constraint_review_child (id INT NOT NULL, "
      "s TEXT ENCODING DICT(32), UNIQUE(id));");
  sql("INSERT INTO constraint_review_child VALUES (7, 'kept');");
  const auto& catalog = getCatalog();
  const auto td = catalog.getMetadataForTable("constraint_review_child", false);
  ASSERT_NE(nullptr, td);
  const auto columns_before = td->nColumns;
  const auto keys_before = td->keyMetainfo;

  queryAndAssertException(
      "ALTER TABLE constraint_review_child ADD " + column_list(definition) + ";",
      "ALTER TABLE ADD COLUMN does not support table constraints or storage directives.");

  EXPECT_EQ(columns_before, td->nColumns);
  EXPECT_EQ(keys_before, td->keyMetainfo);
  EXPECT_EQ(0, td->nShards);
  EXPECT_EQ(0, td->shardedColumnId);
  EXPECT_EQ(nullptr, catalog.getMetadataForColumn(td->tableId, "c"));
  sqlAndCompareResult("SELECT id, s FROM constraint_review_child;", {{i(7), "kept"}});

  sql("ALTER TABLE constraint_review_child ADD " +
      column_list("c INT NOT NULL DEFAULT 9, d TEXT") + ";");
  sql("ALTER TABLE constraint_review_child ADD CONSTRAINT child_pk PRIMARY KEY(c);");
  EXPECT_EQ(columns_before + 2, td->nColumns);
  EXPECT_EQ(size_t(2), catalog.getTableConstraints(td).size());
  sqlAndCompareResult("SELECT id, c FROM constraint_review_child;", {{i(7), i(9)}});
}

INSTANTIATE_TEST_SUITE_P(
    TableConstraintTest,
    AlterAddColumnConstraintTest,
    testing::Combine(
        testing::Bool(),
        testing::Values(
            "c INT NOT NULL, PRIMARY KEY(c)",
            "c INT NOT NULL, UNIQUE(c)",
            "c INT NOT NULL, CONSTRAINT child_uq UNIQUE(c)",
            "c INT, FOREIGN KEY(c) REFERENCES constraint_review_parent(id)",
            "c INT, SHARD KEY(c)",
            "c TEXT, SHARED DICTIONARY(c) REFERENCES constraint_review_child(s)")));

TEST_F(TableConstraintTest, AlterColumnToGeoKeepsForeignKeyOrdinalsValid) {
  sql("CREATE TABLE constraint_review_parent (location TEXT ENCODING NONE, "
      "id INTEGER NOT NULL, PRIMARY KEY (id));");
  sql("CREATE TABLE constraint_review_child (parent_id INTEGER, "
      "FOREIGN KEY (parent_id) REFERENCES constraint_review_parent (id));");
  sql("INSERT INTO constraint_review_parent VALUES ('POINT (1 2)', 7);");
  sql("INSERT INTO constraint_review_child VALUES (7);");
  sql("ALTER TABLE constraint_review_parent ALTER COLUMN location TYPE POINT;");

  const auto& catalog = getCatalog();
  const auto child = catalog.getMetadataForTable("constraint_review_child", false);
  const auto constraints = catalog.getTableConstraints(child);
  ASSERT_EQ(size_t(1), constraints.size());
  const auto& reference = constraints.front().foreign_key_reference;
  ASSERT_TRUE(reference);
  const auto ordinals = catalog.getForeignKeyColumnOrdinals(child);
  ASSERT_EQ(size_t(1), ordinals.at(*constraints.front().name).size());
  auto [handler, session] = getDbHandlerAndSessionId();
  TTableDetails details;
  handler->get_internal_table_details_for_database(
      details, session, "constraint_review_parent", shared::kDefaultDbName);
  const auto ordinal = ordinals.at(*constraints.front().name).front();
  ASSERT_LT(static_cast<size_t>(ordinal), details.row_desc.size());
  EXPECT_EQ("id", details.row_desc[ordinal].col_name);
  sqlAndCompareResult(
      "SELECT p.id, ST_X(p.location), ST_Y(p.location) FROM "
      "constraint_review_parent p JOIN constraint_review_child c ON p.id=c.parent_id;",
      {{i(7), double(1), double(2)}});
}

TEST_F(TableConstraintTest, AlterKeyColumnTypeIsRejectedBeforeMutation) {
  sql("CREATE TABLE constraint_review_parent (id TEXT, PRIMARY KEY (id));");
  sql("CREATE TABLE constraint_review_child (id TEXT, FOREIGN KEY (id) "
      "REFERENCES constraint_review_parent (id));");
  for (const auto table : {"constraint_review_parent", "constraint_review_child"}) {
    EXPECT_ANY_THROW(
        sql(std::string("ALTER TABLE ") + table + " ALTER COLUMN id TYPE INT;"));
    const auto td = getCatalog().getMetadataForTable(table, false);
    EXPECT_TRUE(
        getCatalog().getMetadataForColumn(td->tableId, "id")->columnType.is_string());
  }
}

TEST_F(TableConstraintTest, InternalMarkerNamesAreOrdinaryConstraintNames) {
  sql("CREATE TABLE constraint_review_parent (id INT, code INT, "
      "CONSTRAINT SHARD_KEY PRIMARY KEY (id), CONSTRAINT SHARED_DICT UNIQUE (code));");
  const auto td = getCatalog().getMetadataForTable("constraint_review_parent", false);
  EXPECT_EQ(0, td->nShards);
  const auto constraints = getCatalog().getTableConstraints(td);
  ASSERT_EQ(size_t(2), constraints.size());
  EXPECT_EQ(Catalog_Namespace::TableConstraintType::PrimaryKey, constraints[0].type);
  EXPECT_EQ(Catalog_Namespace::TableConstraintType::Unique, constraints[1].type);
}

TEST_F(TableConstraintTest, StorageDirectivesCoexistWithMarkerNamedConstraints) {
  sql("CREATE TABLE constraint_review_parent (id INT NOT NULL, "
      "a TEXT ENCODING DICT(32), b TEXT, SHARD KEY(id), "
      "SHARED DICTIONARY(b) REFERENCES constraint_review_parent(a), "
      "CONSTRAINT SHARD_KEY PRIMARY KEY(id), CONSTRAINT SHARED_DICT UNIQUE(id)) "
      "WITH (SHARD_COUNT=2);");
  const auto& catalog = getCatalog();
  const auto td = catalog.getMetadataForTable("constraint_review_parent", false);
  ASSERT_NE(nullptr, td);
  EXPECT_EQ(2, td->nShards);
  EXPECT_EQ(catalog.getMetadataForColumn(td->tableId, "id")->columnId,
            td->shardedColumnId);
  const auto a = catalog.getMetadataForColumn(td->tableId, "a");
  const auto b = catalog.getMetadataForColumn(td->tableId, "b");
  ASSERT_NE(nullptr, a);
  ASSERT_NE(nullptr, b);
  EXPECT_EQ(a->columnType.get_comp_param(), b->columnType.get_comp_param());
  const auto constraints = catalog.getTableConstraints(td);
  ASSERT_EQ(size_t(2), constraints.size());
  EXPECT_EQ(Catalog_Namespace::TableConstraintType::PrimaryKey, constraints[0].type);
  EXPECT_EQ(std::optional<std::string>{"SHARD_KEY"}, constraints[0].name);
  EXPECT_EQ(Catalog_Namespace::TableConstraintType::Unique, constraints[1].type);
  EXPECT_EQ(std::optional<std::string>{"SHARED_DICT"}, constraints[1].name);
}

TEST_F(TableConstraintTest, PhysicalShardCannotOwnForeignKey) {
  sql("CREATE TABLE constraint_review_parent (id INT NOT NULL, PRIMARY KEY(id));");
  sql("CREATE TABLE constraint_review_child (id INT, SHARD KEY(id)) WITH "
      "(SHARD_COUNT=2);");
  queryAndAssertException(
      "ALTER TABLE \"constraint_review_child_shard_#1\" ADD CONSTRAINT child_fk "
      "FOREIGN KEY(id) REFERENCES constraint_review_parent(id);",
      "Cannot alter constraints on physical shard constraint_review_child_shard_#1. "
      "Alter the logical table instead.");
  // A rejected declaration must not leave a dependency on the parent.
  queryAndAssertException(
      "ALTER TABLE \"constraint_review_child_shard_#1\" DROP CONSTRAINT unknown_key;",
      "Cannot alter constraints on physical shard constraint_review_child_shard_#1. "
      "Alter the logical table instead.");
  queryAndAssertException(
      "ALTER TABLE constraint_review_parent ADD FOREIGN KEY(id) REFERENCES "
      "\"constraint_review_child_shard_#1\"(id);",
      "A foreign key cannot reference physical shard constraint_review_child_shard_#1. "
      "Reference the logical table instead.");
  sql("DROP TABLE constraint_review_parent;");
}

TEST_F(TableConstraintTest, ShardConstraintsFollowLogicalAddAndDrop) {
  sql("CREATE TABLE constraint_review_parent (id INT NOT NULL, PRIMARY KEY(id));");
  sql("CREATE TABLE constraint_review_child (id INT NOT NULL, SHARD KEY(id)) WITH "
      "(SHARD_COUNT=4);");
  sql("ALTER TABLE constraint_review_child ADD CONSTRAINT child_fk FOREIGN KEY(id) "
      "REFERENCES constraint_review_parent(id);");
  const auto td = getCatalog().getMetadataForTable("constraint_review_child", false);
  const auto shards = getCatalog().getPhysicalTablesDescriptors(td, false);
  ASSERT_EQ(size_t(4), shards.size());
  auto check_metadata = [&](size_t count) {
    for (const auto shard : shards) {
      EXPECT_EQ(count, getCatalog().getTableConstraints(shard).size());
      auto& sqlite = getCatalog().getSqliteConnector();
      sqlite.query("SELECT key_metainfo FROM mapd_table_key_metadata WHERE tableid=" +
                   std::to_string(shard->tableId));
      EXPECT_EQ(shard->keyMetainfo, sqlite.getData<std::string>(0, 0));
    }
  };
  check_metadata(1);
  queryAndAssertException(
      "ALTER TABLE \"constraint_review_child_shard_#1\" DROP CONSTRAINT child_fk;",
      "Cannot alter constraints on physical shard constraint_review_child_shard_#1. "
      "Alter the logical table instead.");
  check_metadata(1);
  sql("ALTER TABLE constraint_review_child DROP CONSTRAINT child_fk;");
  check_metadata(0);
  EXPECT_NO_THROW(sql("DROP TABLE constraint_review_parent;"));
}

TEST_F(TableConstraintTest, PersistentForeignKeyRejectsTemporaryTarget) {
  sql("CREATE TEMPORARY TABLE constraint_review_parent (id INT NOT NULL, PRIMARY "
      "KEY(id));");
  EXPECT_ANY_THROW(
      sql("CREATE TABLE constraint_review_child (id INT, FOREIGN KEY(id) "
          "REFERENCES constraint_review_parent(id));"));
  sql("CREATE TABLE constraint_review_child (id INT);");
  EXPECT_ANY_THROW(
      sql("ALTER TABLE constraint_review_child ADD CONSTRAINT child_fk "
          "FOREIGN KEY(id) REFERENCES constraint_review_parent(id);"));
}

TEST_F(TableConstraintTest, ShardUpdateFailureRollsBackEveryDescriptor) {
  sql("CREATE TABLE constraint_review_parent (id INT, SHARD KEY(id)) WITH "
      "(SHARD_COUNT=4);");
  const auto td = getCatalog().getMetadataForTable("constraint_review_parent", false);
  auto tables = getCatalog().getPhysicalTablesDescriptors(td, false);
  ASSERT_EQ(size_t(4), tables.size());
  auto& sqlite = getCatalog().getSqliteConnector();
  sqlite.query(
      "CREATE TRIGGER fail_constraint_shard BEFORE INSERT ON mapd_constraints "
      "WHEN NEW.owner=" +
      std::to_string(td->tableId) +
      " BEGIN SELECT RAISE(ABORT, 'injected shard update failure'); END;");
  ScopeGuard cleanup = [&] { sqlite.query("DROP TRIGGER fail_constraint_shard;"); };
  EXPECT_ANY_THROW(
      sql("ALTER TABLE constraint_review_parent ADD CONSTRAINT uk UNIQUE(id);"));
  tables.push_back(td);
  for (const auto table : tables) {
    EXPECT_TRUE(getCatalog().getTableConstraints(table).empty());
    sqlite.query("SELECT key_metainfo FROM mapd_table_key_metadata WHERE tableid=" +
                 std::to_string(table->tableId));
    EXPECT_EQ(table->keyMetainfo, sqlite.getData<std::string>(0, 0));
  }
}

TEST_F(TableConstraintTest, TemporaryForeignKeysProtectParentsOnlyForTheirLifetime) {
  sql("CREATE TABLE constraint_review_parent (id INT NOT NULL, PRIMARY KEY(id));");
  sql("CREATE TEMPORARY TABLE constraint_review_child (id INT, CONSTRAINT temp_fk "
      "FOREIGN KEY(id) REFERENCES constraint_review_parent(id));");
  queryAndAssertPartialException("DROP TABLE constraint_review_parent;",
                                 "foreign key temp_fk on table constraint_review_child");
  sql("ALTER TABLE constraint_review_child DROP CONSTRAINT temp_fk;");
  sql("ALTER TABLE constraint_review_child ADD CONSTRAINT replacement "
      "FOREIGN KEY(id) REFERENCES constraint_review_parent(id);");
  queryAndAssertPartialException(
      "DROP TABLE constraint_review_parent;",
      "foreign key replacement on table constraint_review_child");
  sql("DROP TABLE constraint_review_child;");
  sql("DROP TABLE constraint_review_parent;");
}

TEST_F(TableConstraintTest, ShardedSelfReferenceAllowsDrop) {
  sql("CREATE TABLE constraint_review_parent (id INT NOT NULL, parent_id INT, "
      "PRIMARY KEY(id), FOREIGN KEY(parent_id) REFERENCES constraint_review_parent(id), "
      "SHARD KEY(id)) WITH (SHARD_COUNT=4);");
  EXPECT_NO_THROW(sql("DROP TABLE constraint_review_parent;"));
}

TEST_F(TableConstraintTest, PublicTableDetailsDoNotExposeOptimizerOrdinals) {
  const auto previous = system_parameters_.enable_experimental_query_rewrites;
  ScopeGuard restore = [&] {
    system_parameters_.enable_experimental_query_rewrites = previous;
  };
  system_parameters_.enable_experimental_query_rewrites = true;
  sql("CREATE TABLE constraint_review_parent (id INT NOT NULL);");
  sql("ALTER TABLE constraint_review_parent ADD COLUMN k INT NOT NULL DEFAULT 0;");
  sql("ALTER TABLE constraint_review_parent ADD UNIQUE(k);");
  sql("CREATE TABLE constraint_review_child (x INT, CONSTRAINT child_fk "
      "FOREIGN KEY(x) REFERENCES constraint_review_parent(k));");
  const auto key_metadata =
      getCatalog().getMetadataForTable("constraint_review_child", false)->keyMetainfo;
  auto [handler, session] = getDbHandlerAndSessionId();
  for (const bool explicit_database : {false, true}) {
    TTableDetails parent, child;
    if (explicit_database) {
      handler->get_table_details_for_database(
          parent, session, "constraint_review_parent", shared::kDefaultDbName);
      handler->get_table_details_for_database(
          child, session, "constraint_review_child", shared::kDefaultDbName);
    } else {
      handler->get_table_details(parent, session, "constraint_review_parent");
      handler->get_table_details(child, session, "constraint_review_child");
    }
    ASSERT_EQ(2u, parent.row_desc.size());
    EXPECT_EQ("k", parent.row_desc[1].col_name);
    EXPECT_FALSE(child.__isset.foreign_key_column_ordinals);
    EXPECT_FALSE(parent.__isset.num_rows);
    EXPECT_EQ(key_metadata, child.key_metainfo);
  }
  TTableDetails parent, child;
  handler->get_internal_table_details_for_database(
      parent, session, "constraint_review_parent", shared::kDefaultDbName);
  handler->get_internal_table_details_for_database(
      child, session, "constraint_review_child", shared::kDefaultDbName);
  ASSERT_EQ(3u, parent.row_desc.size());
  ASSERT_EQ((std::vector<int32_t>{2}), child.foreign_key_column_ordinals.at("child_fk"));
  EXPECT_EQ("k", parent.row_desc[2].col_name);
  EXPECT_TRUE(parent.__isset.num_rows);
}

TEST_F(TableConstraintTest, PublicTableDetailsLeaveFragmenterUnloaded) {
  const auto previous = system_parameters_.enable_experimental_query_rewrites;
  ScopeGuard restore = [&] {
    system_parameters_.enable_experimental_query_rewrites = previous;
  };
  system_parameters_.enable_experimental_query_rewrites = true;
  sql("CREATE TABLE constraint_review_parent (id INT);");
  auto& catalog = getCatalog();
  const auto td = catalog.getMetadataForTable("constraint_review_parent", false);
  catalog.removeFragmenterForTable(td->tableId);
  ASSERT_EQ(nullptr, td->fragmenter);
  auto [handler, session] = getDbHandlerAndSessionId();
  TTableDetails details;
  handler->get_table_details(details, session, "constraint_review_parent");
  EXPECT_EQ(nullptr, td->fragmenter);
  EXPECT_FALSE(details.__isset.num_rows);
  TTableDetails public_for_database;
  handler->get_table_details_for_database(
      public_for_database, session, "constraint_review_parent", shared::kDefaultDbName);
  EXPECT_EQ(nullptr, td->fragmenter);
  EXPECT_FALSE(public_for_database.__isset.num_rows);
  TTableDetails internal;
  handler->get_internal_table_details_for_database(
      internal, session, "constraint_review_parent", shared::kDefaultDbName);
  EXPECT_NE(nullptr, td->fragmenter);
  EXPECT_TRUE(internal.__isset.num_rows);
  EXPECT_EQ(0, internal.num_rows);
}

TEST_F(TableConstraintTest, RowCountsExcludeExternalTablesAndIncludeShards) {
  const auto previous = system_parameters_.enable_experimental_query_rewrites;
  ScopeGuard restore = [&] {
    system_parameters_.enable_experimental_query_rewrites = previous;
  };
  system_parameters_.enable_experimental_query_rewrites = true;
  sql("CREATE TABLE constraint_review_parent (id INT, SHARD KEY(id)) WITH "
      "(SHARD_COUNT=4);");
  sql("INSERT INTO constraint_review_parent VALUES(1),(2),(3),(4),(5);");
  auto [handler, session] = getDbHandlerAndSessionId();
  TTableDetails details;
  handler->get_internal_table_details_for_database(
      details, session, "constraint_review_parent", shared::kDefaultDbName);
  EXPECT_TRUE(details.__isset.num_rows);
  EXPECT_EQ(5, details.num_rows);
  sql("INSERT INTO constraint_review_parent VALUES(6);");
  handler->get_internal_table_details_for_database(
      details, session, "constraint_review_parent", shared::kDefaultDbName);
  EXPECT_EQ(6, details.num_rows);
  const auto path = bf::absolute(bf::path(BASE_PATH) / "constraint-review.csv");
  bf::copy_file(getTestFilePath(), path);
  ScopeGuard remove_file = [&] { bf::remove(path); };
  sql("CREATE FOREIGN TABLE constraint_review_child (id INT) SERVER "
      "default_local_delimited "
      "WITH (file_path='" +
      path.string() + "');");
  bf::remove(path);
  TTableDetails external;
  EXPECT_NO_THROW(handler->get_internal_table_details_for_database(
      external, session, "constraint_review_child", shared::kDefaultDbName));
  EXPECT_FALSE(external.__isset.num_rows);
}

TEST_F(TableConstraintTest, AlterConstraintRejectsInvalidDefinitions) {
  sql("CREATE TABLE constraint_review_parent (id INT NOT NULL, code INT NOT NULL, "
      "PRIMARY KEY(id));");
  sql("CREATE TABLE constraint_review_child (a INT, b INT);");
  queryAndAssertPartialException(
      "ALTER TABLE constraint_review_child ADD FOREIGN KEY(a) REFERENCES "
      "constraint_review_missing(id);",
      "Referenced table constraint_review_missing does not exist.");
  queryAndAssertPartialException(
      "ALTER TABLE constraint_review_child ADD UNIQUE(absent);",
      "Column absent does not exist for table constraint_review_child.");
  queryAndAssertPartialException(
      "ALTER TABLE constraint_review_child ADD FOREIGN KEY(a,b) REFERENCES "
      "constraint_review_parent(id);",
      "Foreign key column count does not match referenced key column count.");
  queryAndAssertPartialException(
      "ALTER TABLE constraint_review_child ADD FOREIGN KEY(a) REFERENCES "
      "constraint_review_parent(code);",
      "references non-unique columns");
  queryAndAssertPartialException(
      "ALTER TABLE constraint_review_parent ADD PRIMARY KEY(code);",
      "already has a primary key");
  sql("ALTER TABLE constraint_review_child ADD CONSTRAINT child_uq UNIQUE(a);");
  for (const auto name : {"child_uq", "CHILD_UQ"}) {
    queryAndAssertPartialException(
        std::string("ALTER TABLE constraint_review_child ADD CONSTRAINT ") + name +
            " UNIQUE(b);",
        "already exists on table constraint_review_child");
  }
  queryAndAssertPartialException("ALTER TABLE constraint_review_child ADD UNIQUE(a);",
                                 "Equivalent UNIQUE constraint already exists");
  queryAndAssertPartialException(
      "ALTER TABLE constraint_review_child DROP CONSTRAINT absent;",
      "Constraint absent does not exist on table constraint_review_child");
  sql("ALTER TABLE constraint_review_child DROP CONSTRAINT CHILD_UQ;");
  EXPECT_TRUE(getCatalog()
                  .getTableConstraints(
                      getCatalog().getMetadataForTable("constraint_review_child", false))
                  .empty());
}

TEST_F(TableConstraintTest, ConstraintChangesPersistInCatalog) {
  sql("CREATE TABLE constraint_review_parent (id INT NOT NULL);");
  auto& catalog = getCatalog();
  const auto td = catalog.getMetadataForTable("constraint_review_parent", false);
  const auto persisted = [&] {
    auto& connector = catalog.getSqliteConnector();
    connector.query_with_text_params(
        "SELECT key_metainfo FROM mapd_table_key_metadata WHERE tableid = ?",
        std::vector<std::string>{std::to_string(td->tableId)});
    return connector.getData<std::string>(0, 0);
  };
  const auto original = td->keyMetainfo;
  EXPECT_EQ(original, persisted());
  sql("ALTER TABLE constraint_review_parent ADD CONSTRAINT parent_pk PRIMARY KEY(id);");
  EXPECT_EQ(td->keyMetainfo, persisted());
  EXPECT_NE(std::string::npos, persisted().find("parent_pk"));
  sql("ALTER TABLE constraint_review_parent DROP CONSTRAINT parent_pk;");
  EXPECT_EQ(original, td->keyMetainfo);
  EXPECT_EQ(original, persisted());
}

class ForeignKeyIdentityTest : public TableConstraintTest,
                               public testing::WithParamInterface<bool> {};

TEST_P(ForeignKeyIdentityTest, DistinguishesReferencedTablesAndColumns) {
  sql("CREATE TABLE identity_parent_a (id INT, other INT, PRIMARY KEY(id), "
      "UNIQUE(other));");
  sql("CREATE TABLE identity_parent_b (id INT, PRIMARY KEY(id));");
  ScopeGuard cleanup = [&] {
    sql("DROP TABLE IF EXISTS identity_child;");
    sql("DROP TABLE identity_parent_b;");
    sql("DROP TABLE identity_parent_a;");
  };
  const std::vector<std::string> declarations{
      "CONSTRAINT fk_a FOREIGN KEY(x) REFERENCES identity_parent_a(id)",
      "CONSTRAINT fk_b FOREIGN KEY(x) REFERENCES identity_parent_b(id)",
      "CONSTRAINT fk_other FOREIGN KEY(x) REFERENCES identity_parent_a(other)"};
  if (GetParam()) {
    sql("CREATE TABLE identity_child (x INT);");
    for (const auto& declaration : declarations) {
      sql("ALTER TABLE identity_child ADD " + declaration + ";");
    }
  } else {
    sql("CREATE TABLE identity_child (x INT, " +
        boost::algorithm::join(declarations, ", ") + ");");
  }
  const auto td = getCatalog().getMetadataForTable("identity_child", false);
  const auto constraints = getCatalog().getTableConstraints(td);
  ASSERT_EQ(3u, constraints.size());
  for (const auto& constraint : constraints) {
    ASSERT_TRUE(constraint.foreign_key_reference);
  }
  EXPECT_EQ("identity_parent_a", constraints[0].foreign_key_reference->table_name);
  EXPECT_EQ("identity_parent_b", constraints[1].foreign_key_reference->table_name);
  EXPECT_EQ((std::vector<std::string>{"other"}),
            constraints[2].foreign_key_reference->column_names);
  queryAndAssertPartialException(
      "ALTER TABLE identity_child ADD CONSTRAINT duplicate_fk FOREIGN KEY(X) "
      "REFERENCES IDENTITY_PARENT_A(ID);",
      "Equivalent FOREIGN KEY constraint already exists");
  EXPECT_EQ(3u, getCatalog().getTableConstraints(td).size());
}

TEST_P(ForeignKeyIdentityTest, RejectsEquivalentDeclarationsWithDifferentNames) {
  sql("CREATE TABLE identity_parent_a (id INT, PRIMARY KEY(id));");
  ScopeGuard cleanup = [&] {
    sql("DROP TABLE IF EXISTS identity_child;");
    sql("DROP TABLE identity_parent_a;");
  };
  const std::string first =
      "CONSTRAINT fk_a FOREIGN KEY(x) REFERENCES identity_parent_a(id)";
  const std::string duplicate =
      "CONSTRAINT fk_b FOREIGN KEY(X) REFERENCES IDENTITY_PARENT_A(ID)";
  if (GetParam()) {
    sql("CREATE TABLE identity_child (x INT, " + first + ");");
    queryAndAssertPartialException("ALTER TABLE identity_child ADD " + duplicate + ";",
                                   "Equivalent FOREIGN KEY constraint already exists");
  } else {
    queryAndAssertPartialException(
        "CREATE TABLE identity_child (x INT, " + first + ", " + duplicate + ");",
        "Equivalent FOREIGN KEY constraint already exists");
    EXPECT_EQ(nullptr, getCatalog().getMetadataForTable("identity_child", false));
  }
}

INSTANTIATE_TEST_SUITE_P(CreateAndAlter, ForeignKeyIdentityTest, testing::Bool());

class ConstraintNameReservationTest
    : public TableConstraintTest,
      public testing::WithParamInterface<std::tuple<std::string, bool, bool>> {};

TEST_P(ConstraintNameReservationTest, ExplicitNamesTakePriorityInEitherOrder) {
  const auto [kind, explicit_first, sharded] = GetParam();
  const std::string suffix = kind == "PRIMARY KEY" ? "pkey"
                             : kind == "UNIQUE"    ? "key"
                                                   : "fkey";
  const std::string base_name = "name_child_a_" + suffix;
  sql("CREATE TABLE name_parent (id INT, PRIMARY KEY(id));");
  for (const auto& explicit_name : {base_name, boost::to_upper_copy(base_name)}) {
    SCOPED_TRACE(explicit_name);
    const auto unnamed =
        kind + "(a)" + (kind == "FOREIGN KEY" ? " REFERENCES name_parent(id)" : "");
    const auto named = "CONSTRAINT " + explicit_name + " UNIQUE(b)";
    const auto declarations =
        explicit_first ? named + ", " + unnamed : unnamed + ", " + named;
    sql("CREATE TABLE name_child (a INT NOT NULL, b INT, " + declarations +
        (sharded ? ", SHARD KEY(a)" : "") + ")" +
        (sharded ? " WITH (SHARD_COUNT=2)" : "") + ";");
    auto& catalog = getCatalog();
    const auto td = catalog.getMetadataForTable("name_child", false);
    const auto constraints = catalog.getTableConstraints(td);
    ASSERT_EQ(2u, constraints.size());
    const auto& explicit_constraint = constraints[explicit_first ? 0 : 1];
    const auto& generated_constraint = constraints[explicit_first ? 1 : 0];
    EXPECT_EQ(explicit_name, explicit_constraint.name.value());
    EXPECT_EQ((std::vector<std::string>{"b"}), explicit_constraint.column_names);
    EXPECT_EQ(base_name + "_2", generated_constraint.name.value());
    EXPECT_EQ((std::vector<std::string>{"a"}), generated_constraint.column_names);
    if (kind == "FOREIGN KEY") {
      ASSERT_TRUE(generated_constraint.foreign_key_reference);
      EXPECT_EQ("name_parent", generated_constraint.foreign_key_reference->table_name);
      EXPECT_EQ((std::vector<int32_t>{0}),
                catalog.getForeignKeyColumnOrdinals(td).at(base_name + "_2"));
    }
    const auto metadata = td->keyMetainfo;
    auto tables = catalog.getPhysicalTablesDescriptors(td);
    if (sharded) {
      tables.push_back(td);
    }
    for (const auto table : tables) {
      EXPECT_EQ(metadata, table->keyMetainfo);
      auto& connector = catalog.getSqliteConnector();
      connector.query_with_text_params(
          "SELECT key_metainfo FROM mapd_table_key_metadata WHERE tableid = ?",
          std::vector<std::string>{std::to_string(table->tableId)});
      EXPECT_EQ(metadata, connector.getData<std::string>(0, 0));
    }
    const auto ddl = catalog.dumpCreateTable(td, false);
    sql("DROP TABLE name_child;");
    sql(ddl);
    EXPECT_EQ(metadata, catalog.getMetadataForTable("name_child", false)->keyMetainfo);
    sql("DROP TABLE name_child;");
  }
}

INSTANTIATE_TEST_SUITE_P(
    KeyKindOrderAndSharding,
    ConstraintNameReservationTest,
    testing::Combine(testing::Values("PRIMARY KEY", "UNIQUE", "FOREIGN KEY"),
                     testing::Bool(),
                     testing::Bool()));

TEST_F(TableConstraintTest, GeneratedForeignKeyNamesSkipReservedAndGeneratedSuffixes) {
  sql("CREATE TABLE name_parent_a (id INT, PRIMARY KEY(id));");
  sql("CREATE TABLE name_parent_b (id INT, PRIMARY KEY(id));");
  sql("CREATE TABLE name_child (a INT, b INT, c INT, "
      "FOREIGN KEY(a) REFERENCES name_parent_a(id), "
      "FOREIGN KEY(a) REFERENCES name_parent_b(id), "
      "CONSTRAINT name_child_a_fkey UNIQUE(b), "
      "CONSTRAINT name_child_a_fkey_2 UNIQUE(c));");
  auto& catalog = getCatalog();
  const auto td = catalog.getMetadataForTable("name_child", false);
  const auto constraints = catalog.getTableConstraints(td);
  ASSERT_EQ(4u, constraints.size());
  EXPECT_EQ("name_child_a_fkey_3", constraints[0].name.value());
  EXPECT_EQ("name_child_a_fkey_4", constraints[1].name.value());
  EXPECT_EQ("name_child_a_fkey", constraints[2].name.value());
  EXPECT_EQ("name_child_a_fkey_2", constraints[3].name.value());
  ASSERT_TRUE(constraints[0].foreign_key_reference);
  ASSERT_TRUE(constraints[1].foreign_key_reference);
  EXPECT_EQ("name_parent_a", constraints[0].foreign_key_reference->table_name);
  EXPECT_EQ("name_parent_b", constraints[1].foreign_key_reference->table_name);
  const auto ordinals = catalog.getForeignKeyColumnOrdinals(td);
  EXPECT_EQ((std::vector<int32_t>{0}), ordinals.at("name_child_a_fkey_3"));
  EXPECT_EQ((std::vector<int32_t>{0}), ordinals.at("name_child_a_fkey_4"));
}

TEST_F(TableConstraintTest, UncontestedGeneratedConstraintNamesAreUnchanged) {
  sql("CREATE TABLE name_parent (id INT, PRIMARY KEY(id));");
  sql("CREATE TABLE name_child (a INT, b INT, c INT, PRIMARY KEY(a), UNIQUE(b), "
      "FOREIGN KEY(c) REFERENCES name_parent(id));");
  const auto constraints = getCatalog().getTableConstraints(
      getCatalog().getMetadataForTable("name_child", false));
  ASSERT_EQ(3u, constraints.size());
  EXPECT_EQ("name_child_a_pkey", constraints[0].name.value());
  EXPECT_EQ("name_child_b_key", constraints[1].name.value());
  EXPECT_EQ("name_child_c_fkey", constraints[2].name.value());
}

TEST_F(TableConstraintTest, DuplicateExplicitConstraintNamesStillRejectCreate) {
  for (const auto name : {"named_key", "NAMED_KEY"}) {
    SCOPED_TRACE(name);
    queryAndAssertPartialException(
        "CREATE TABLE name_child (a INT, b INT, CONSTRAINT named_key UNIQUE(a), "
        "CONSTRAINT " +
            std::string(name) + " UNIQUE(b));",
        "already exists on table name_child");
    EXPECT_EQ(nullptr, getCatalog().getMetadataForTable("name_child", false));
  }
}

TEST_F(TableConstraintTest, AlterGeneratedConstraintNamesAvoidExistingNames) {
  sql("CREATE TABLE name_child (a INT, b INT, c INT, d INT, "
      "CONSTRAINT NAME_CHILD_A_KEY UNIQUE(b), "
      "CONSTRAINT name_child_a_key_2 UNIQUE(c));");
  sql("ALTER TABLE name_child ADD UNIQUE(a);");
  auto& catalog = getCatalog();
  const auto td = catalog.getMetadataForTable("name_child", false);
  const auto constraints = catalog.getTableConstraints(td);
  ASSERT_EQ(3u, constraints.size());
  EXPECT_EQ("name_child_a_key_3", constraints[2].name.value());
  EXPECT_EQ((std::vector<std::string>{"a"}), constraints[2].column_names);
  const auto metadata = td->keyMetainfo;
  queryAndAssertPartialException(
      "ALTER TABLE name_child ADD CONSTRAINT name_child_a_key UNIQUE(d);",
      "already exists on table name_child");
  EXPECT_EQ(metadata, td->keyMetainfo);
  auto& connector = catalog.getSqliteConnector();
  connector.query_with_text_params(
      "SELECT key_metainfo FROM mapd_table_key_metadata WHERE tableid = ?",
      std::vector<std::string>{std::to_string(td->tableId)});
  EXPECT_EQ(metadata, connector.getData<std::string>(0, 0));
}

class UniqueKeyMatchingTest : public TableConstraintTest,
                              public testing::WithParamInterface<bool> {
 protected:
  void createWithConstraints(const std::string& table,
                             const std::string& columns,
                             const std::vector<std::string>& constraints) {
    if (GetParam()) {
      sql("CREATE TABLE " + table + " (" + columns + ");");
      for (const auto& constraint : constraints) {
        sql("ALTER TABLE " + table + " ADD " + constraint + ";");
      }
    } else {
      sql("CREATE TABLE " + table + " (" + columns + ", " +
          boost::algorithm::join(constraints, ", ") + ");");
    }
  }
};

TEST_P(UniqueKeyMatchingTest, ReorderedReferencesPreserveColumnPairs) {
  for (const auto key : {"PRIMARY KEY", "UNIQUE"}) {
    SCOPED_TRACE(key);
    sql(std::string("CREATE TABLE key_parent (a INT NOT NULL, b BIGINT NOT NULL, ") +
        key + "(a,b));");
    createWithConstraints("key_child",
                          "x INT, y BIGINT",
                          {"CONSTRAINT child_fk FOREIGN KEY(y,x) "
                           "REFERENCES KEY_PARENT(B,A)"});
    auto& catalog = getCatalog();
    const auto child = catalog.getMetadataForTable("key_child", false);
    const auto constraints = catalog.getTableConstraints(child);
    ASSERT_EQ(1u, constraints.size());
    EXPECT_EQ((std::vector<std::string>{"y", "x"}), constraints[0].column_names);
    ASSERT_TRUE(constraints[0].foreign_key_reference);
    EXPECT_EQ((std::vector<std::string>{"b", "a"}),
              constraints[0].foreign_key_reference->column_names);
    EXPECT_EQ((std::vector<int32_t>{1, 0}),
              catalog.getForeignKeyColumnOrdinals(child).at("child_fk"));
    EXPECT_EQ(
        (std::vector<std::string>{"a", "b"}),
        catalog.getTableConstraints(catalog.getMetadataForTable("key_parent", false))[0]
            .column_names);
    const auto metadata = child->keyMetainfo;
    const auto ddl = catalog.dumpCreateTable(child, false);
    sql("DROP TABLE key_child;");
    sql(ddl);
    EXPECT_EQ(metadata, catalog.getMetadataForTable("key_child", false)->keyMetainfo);
    sql("DROP TABLE key_child;");
    sql("DROP TABLE key_parent;");
  }
}

TEST_P(UniqueKeyMatchingTest, RejectsReorderedDuplicateUniqueKeys) {
  if (GetParam()) {
    sql("CREATE TABLE key_parent (a INT, b INT, CONSTRAINT first_key UNIQUE(a,b));");
    const auto td = getCatalog().getMetadataForTable("key_parent", false);
    const auto metadata = td->keyMetainfo;
    queryAndAssertPartialException(
        "ALTER TABLE key_parent ADD CONSTRAINT second_key UNIQUE(B,A);",
        "Equivalent UNIQUE constraint already exists");
    EXPECT_EQ(metadata, td->keyMetainfo);
  } else {
    queryAndAssertPartialException(
        "CREATE TABLE key_parent (a INT, b INT, CONSTRAINT first_key UNIQUE(a,b), "
        "CONSTRAINT second_key UNIQUE(B,A));",
        "Equivalent UNIQUE constraint already exists");
    EXPECT_EQ(nullptr, getCatalog().getMetadataForTable("key_parent", false));
  }
}

TEST_P(UniqueKeyMatchingTest, DistinctKeysDoNotQualifyPartialOrSupersetReferences) {
  createWithConstraints(
      "key_parent", "a INT, b INT, c INT", {"UNIQUE(a,b)", "UNIQUE(b,c)"});
  sql("CREATE TABLE key_child (x INT, y INT, z INT);");
  for (const auto& columns :
       {std::make_pair("x", "a"), std::make_pair("x,y,z", "a,b,c")}) {
    queryAndAssertPartialException("ALTER TABLE key_child ADD FOREIGN KEY(" +
                                       std::string(columns.first) +
                                       ") REFERENCES key_parent(" + columns.second + ");",
                                   "references non-unique columns");
  }
  EXPECT_TRUE(
      getCatalog()
          .getTableConstraints(getCatalog().getMetadataForTable("key_child", false))
          .empty());
  EXPECT_EQ(
      2u,
      getCatalog()
          .getTableConstraints(getCatalog().getMetadataForTable("key_parent", false))
          .size());
}

TEST_P(UniqueKeyMatchingTest, DifferentForeignKeyPairingsRemainDistinct) {
  sql("CREATE TABLE key_parent (a INT, b INT, c INT, UNIQUE(a,b,c));");
  createWithConstraints(
      "key_child",
      "x INT, y INT, z INT",
      {"CONSTRAINT fk_abc FOREIGN KEY(x,y,z) REFERENCES key_parent(a,b,c)",
       "CONSTRAINT fk_bac FOREIGN KEY(x,y,z) REFERENCES key_parent(b,a,c)",
       "CONSTRAINT fk_zyx FOREIGN KEY(z,y,x) REFERENCES key_parent(a,b,c)"});
  const auto child = getCatalog().getMetadataForTable("key_child", false);
  const auto constraints = getCatalog().getTableConstraints(child);
  ASSERT_EQ(3u, constraints.size());
  EXPECT_EQ((std::vector<std::string>{"z", "y", "x"}), constraints[2].column_names);
  const auto ordinals = getCatalog().getForeignKeyColumnOrdinals(child);
  EXPECT_EQ((std::vector<int32_t>{0, 1, 2}), ordinals.at("fk_abc"));
  EXPECT_EQ((std::vector<int32_t>{1, 0, 2}), ordinals.at("fk_bac"));
  EXPECT_EQ((std::vector<int32_t>{0, 1, 2}), ordinals.at("fk_zyx"));
  queryAndAssertPartialException(
      "ALTER TABLE key_child ADD CONSTRAINT fk_duplicate FOREIGN KEY(X,Y,Z) "
      "REFERENCES KEY_PARENT(B,A,C);",
      "Equivalent FOREIGN KEY constraint already exists");
}

TEST_P(UniqueKeyMatchingTest, RejectsReorderedDuplicateForeignKeyPairs) {
  sql("CREATE TABLE key_parent (a INT, b INT, PRIMARY KEY(a,b));");
  const std::string first =
      "CONSTRAINT fk_xy FOREIGN KEY(x,y) REFERENCES key_parent(a,b)";
  const std::string reordered =
      "CONSTRAINT fk_yx FOREIGN KEY(Y,X) REFERENCES KEY_PARENT(B,A)";
  if (GetParam()) {
    sql("CREATE TABLE key_child (x INT, y INT, " + first + ");");
    const auto child = getCatalog().getMetadataForTable("key_child", false);
    const auto metadata = child->keyMetainfo;
    queryAndAssertPartialException("ALTER TABLE key_child ADD " + reordered + ";",
                                   "Equivalent FOREIGN KEY constraint already exists");
    EXPECT_EQ(metadata, child->keyMetainfo);
  } else {
    queryAndAssertPartialException(
        "CREATE TABLE key_child (x INT, y INT, " + first + ", " + reordered + ");",
        "Equivalent FOREIGN KEY constraint already exists");
    EXPECT_EQ(nullptr, getCatalog().getMetadataForTable("key_child", false));
  }
}

TEST_P(UniqueKeyMatchingTest, ReorderedSelfReferencePreservesColumnPairs) {
  createWithConstraints(
      "key_parent",
      "a INT NOT NULL, b BIGINT NOT NULL, x INT, y BIGINT",
      {"PRIMARY KEY(a,b)",
       "CONSTRAINT self_fk FOREIGN KEY(y,x) REFERENCES key_parent(b,a)"});
  const auto td = getCatalog().getMetadataForTable("key_parent", false);
  EXPECT_EQ((std::vector<int32_t>{1, 0}),
            getCatalog().getForeignKeyColumnOrdinals(td).at("self_fk"));
}

TEST_P(UniqueKeyMatchingTest, ReorderedReferenceStillChecksTypesPositionally) {
  sql("CREATE TABLE key_parent (a INT, b BIGINT, UNIQUE(a,b));");
  if (GetParam()) {
    sql("CREATE TABLE key_child (x INT, y BIGINT);");
  }
  queryAndAssertPartialException(
      std::string(GetParam() ? "ALTER TABLE key_child ADD "
                             : "CREATE TABLE key_child (x INT, y BIGINT, ") +
          "FOREIGN KEY(x,y) REFERENCES key_parent(b,a)" + (GetParam() ? ";" : ");"),
      "has type");
  const auto td = getCatalog().getMetadataForTable("key_child", false);
  if (GetParam()) {
    ASSERT_NE(nullptr, td);
    EXPECT_TRUE(getCatalog().getTableConstraints(td).empty());
  } else {
    EXPECT_EQ(nullptr, td);
  }
}

INSTANTIATE_TEST_SUITE_P(CreateAndAlter, UniqueKeyMatchingTest, testing::Bool());

class UniqueKeyDropTest : public TableConstraintTest,
                          public testing::WithParamInterface<std::tuple<bool, bool>> {
 protected:
  void checkAlternativeKey(const bool self_reference) {
    const auto [sharded, drop_primary] = GetParam();
    sql(std::string("CREATE TABLE key_parent (a INT NOT NULL, b INT NOT NULL, c INT, ") +
        "CONSTRAINT parent_pk PRIMARY KEY(a,b), CONSTRAINT parent_uq UNIQUE(b,a), "
        "CONSTRAINT other_uq UNIQUE(b,c)" +
        (sharded ? ", SHARD KEY(a)" : "") + ")" +
        (sharded ? " WITH (SHARD_COUNT=2)" : "") + ";");
    const std::string child_name = self_reference ? "key_parent" : "key_child";
    if (!self_reference) {
      sql("CREATE TABLE key_child (a INT, b INT);");
    }
    const std::string columns = drop_primary ? "a,b" : "b,a";
    sql("ALTER TABLE " + child_name +
        " ADD CONSTRAINT child_fk FOREIGN KEY(a,b) "
        "REFERENCES key_parent(" +
        columns + ");");
    auto& catalog = getCatalog();
    const auto parent = catalog.getMetadataForTable("key_parent", false);
    const auto child = catalog.getMetadataForTable(child_name, false);
    const auto ordinals = catalog.getForeignKeyColumnOrdinals(child);
    const std::string dropped = drop_primary ? "parent_pk" : "parent_uq";
    const std::string remaining = drop_primary ? "parent_uq" : "parent_pk";
    sql("ALTER TABLE key_parent DROP CONSTRAINT " + dropped + ";");
    const auto constraints = catalog.getTableConstraints(parent);
    ASSERT_EQ(self_reference ? 3u : 2u, constraints.size());
    EXPECT_EQ(remaining, constraints[0].name.value());
    const auto metadata = parent->keyMetainfo;
    queryAndAssertPartialException(
        "ALTER TABLE key_parent DROP CONSTRAINT " + remaining + ";",
        "because foreign key child_fk on table " + child_name + " depends on it.");
    EXPECT_EQ(metadata, parent->keyMetainfo);
    EXPECT_EQ(ordinals, catalog.getForeignKeyColumnOrdinals(child));
    auto tables = catalog.getPhysicalTablesDescriptors(parent);
    if (sharded) {
      tables.push_back(parent);
    }
    for (const auto td : tables) {
      EXPECT_EQ(metadata, td->keyMetainfo);
      auto& connector = catalog.getSqliteConnector();
      connector.query_with_text_params(
          "SELECT key_metainfo FROM mapd_table_key_metadata WHERE tableid = ?",
          std::vector<std::string>{std::to_string(td->tableId)});
      EXPECT_EQ(metadata, connector.getData<std::string>(0, 0));
    }
    sql("ALTER TABLE " + child_name + " DROP CONSTRAINT child_fk;");
    sql("ALTER TABLE key_parent DROP CONSTRAINT " + remaining + ";");
  }
};

TEST_P(UniqueKeyDropTest, ExternalReferenceRetainsAnAlternativeKey) {
  checkAlternativeKey(false);
}

TEST_P(UniqueKeyDropTest, SelfReferenceRetainsAnAlternativeKey) {
  checkAlternativeKey(true);
}

INSTANTIATE_TEST_SUITE_P(ShardedAndPrimary,
                         UniqueKeyDropTest,
                         testing::Combine(testing::Bool(), testing::Bool()));

TEST_F(TableConstraintTest, UniqueKeyCanReplaceReferencedPrimaryKey) {
  sql("CREATE TABLE key_parent (id INT, CONSTRAINT parent_pk PRIMARY KEY(id), "
      "CONSTRAINT parent_uq UNIQUE(id));");
  sql("CREATE TABLE key_child (id INT, FOREIGN KEY(id) REFERENCES key_parent(id));");
  sql("ALTER TABLE key_parent DROP CONSTRAINT parent_pk;");
  queryAndAssertPartialException("ALTER TABLE key_parent DROP CONSTRAINT parent_uq;",
                                 "depends on it");
}

TEST_F(TableConstraintTest, ShowCreateRoundTripsConstraints) {
  sql("CREATE TABLE constraint_review_parent (id INT NOT NULL, code INT, "
      "CONSTRAINT parent_pk PRIMARY KEY(id), CONSTRAINT parent_uq UNIQUE(code));");
  sql("CREATE TABLE constraint_review_child (id INT, CONSTRAINT child_fk "
      "FOREIGN KEY(id) REFERENCES constraint_review_parent(id));");
  auto& catalog = getCatalog();
  const auto parent = catalog.getMetadataForTable("constraint_review_parent", false);
  const auto child = catalog.getMetadataForTable("constraint_review_child", false);
  const auto parent_metadata = parent->keyMetainfo;
  const auto child_metadata = child->keyMetainfo;
  const auto ordinals = catalog.getForeignKeyColumnOrdinals(child);
  const auto parent_ddl = catalog.dumpCreateTable(parent, false);
  const auto child_ddl = catalog.dumpCreateTable(child, false);
  EXPECT_NE(std::string::npos, parent_ddl.find("PRIMARY KEY"));
  EXPECT_NE(std::string::npos, parent_ddl.find("UNIQUE"));
  EXPECT_NE(std::string::npos, child_ddl.find("FOREIGN KEY"));
  sql("DROP TABLE constraint_review_child;");
  sql("DROP TABLE constraint_review_parent;");
  sql(parent_ddl);
  sql(child_ddl);
  EXPECT_EQ(parent_metadata,
            catalog.getMetadataForTable("constraint_review_parent", false)->keyMetainfo);
  const auto recreated = catalog.getMetadataForTable("constraint_review_child", false);
  EXPECT_EQ(child_metadata, recreated->keyMetainfo);
  EXPECT_EQ(ordinals, catalog.getForeignKeyColumnOrdinals(recreated));
}

TEST_F(TableConstraintTest, RowCountsRequireRewritesAndExcludeViews) {
  const auto previous = system_parameters_.enable_experimental_query_rewrites;
  ScopeGuard restore = [&] {
    system_parameters_.enable_experimental_query_rewrites = previous;
  };
  sql("CREATE TABLE constraint_review_parent (id INT);");
  sql("INSERT INTO constraint_review_parent VALUES(1),(2);");
  sql("CREATE VIEW constraint_review_view AS SELECT id FROM constraint_review_parent;");
  auto [handler, session] = getDbHandlerAndSessionId();
  const auto details = [&](const std::string& table) {
    TTableDetails result;
    handler->get_internal_table_details_for_database(
        result, session, table, shared::kDefaultDbName);
    return result;
  };
  system_parameters_.enable_experimental_query_rewrites = false;
  EXPECT_FALSE(details("constraint_review_parent").__isset.num_rows);
  system_parameters_.enable_experimental_query_rewrites = true;
  const auto native = details("constraint_review_parent");
  EXPECT_TRUE(native.__isset.num_rows);
  EXPECT_EQ(2, native.num_rows);
  EXPECT_FALSE(details("constraint_review_view").__isset.num_rows);
}

TEST_F(TableConstraintTest, ViewDetailsDoNotHoldViewLockWhileWaitingForSource) {
  sql("CREATE TABLE constraint_review_parent (id INT);");
  sql("CREATE VIEW constraint_review_view AS "
      "SELECT id AS projected_id FROM constraint_review_parent;");
  auto& catalog = getCatalog();
  auto key = [&](const char* name) -> ChunkKey {
    return {catalog.getDatabaseId(), catalog.getMetadataForTable(name, false)->tableId};
  };
  const auto source_key = key("constraint_review_parent");
  auto& schemas = lockmgr::TableSchemaLockMgr::instance();
  auto* source_schema = schemas.getTableMutex(source_key);
  auto* view_schema = schemas.getTableMutex(key("constraint_review_view"));
  auto [handler, session] = getDbHandlerAndSessionId();
  std::future<TTableDetails> reader;
  {
    auto block_source = lockmgr::TableDataLockMgr::getWriteLockForTable(source_key);
    reader = std::async(std::launch::async, [handler = handler, session = session] {
      TTableDetails details;
      handler->get_internal_table_details_for_database(
          details, session, "constraint_review_view", shared::kDefaultDbName);
      return details;
    });
    // The planner takes the source schema lock before waiting for its data lock.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!source_schema->isAcquired() && std::chrono::steady_clock::now() < deadline &&
           reader.wait_for(std::chrono::milliseconds(1)) != std::future_status::ready) {
    }
    ASSERT_TRUE(source_schema->isAcquired());
    lockmgr::WriteLockBase view_ddl(*view_schema, std::try_to_lock);
    EXPECT_TRUE(view_ddl.owns_lock());
  }
  const auto details = reader.get();
  EXPECT_EQ(TTableType::VIEW, details.table_type);
  ASSERT_EQ(1u, details.row_desc.size());
  EXPECT_EQ("projected_id", details.row_desc.front().col_name);
}

class ForeignKeyMetadataTest : public TableConstraintTest,
                               public testing::WithParamInterface<bool> {
 protected:
  TTableDetails getTableDetails() {
    auto [handler, session] = getDbHandlerAndSessionId();
    TTableDetails details;
    if (GetParam()) {
      handler->get_internal_table_details_for_database(
          details,
          session,
          "constraint_review_child",
          getCatalog().getCurrentDB().dbName);
    } else {
      handler->get_table_details(details, session, "constraint_review_child");
    }
    return details;
  }
};

TEST_P(ForeignKeyMetadataTest, OrdinalsRequireRewritesButNotTrust) {
  const auto previous_rewrites = system_parameters_.enable_experimental_query_rewrites;
  const auto previous_trust = system_parameters_.trust_unenforced_table_constraints;
  ScopeGuard restore = [&] {
    system_parameters_.enable_experimental_query_rewrites = previous_rewrites;
    system_parameters_.trust_unenforced_table_constraints = previous_trust;
  };
  sql("CREATE TABLE constraint_review_parent (p1 INT, p2 INT, PRIMARY KEY(p2,p1));");
  sql("CREATE TABLE constraint_review_child (a INT, b INT, CONSTRAINT child_fk "
      "FOREIGN KEY(a,b) REFERENCES constraint_review_parent(p2,p1));");
  const auto metadata =
      getCatalog().getMetadataForTable("constraint_review_child", false)->keyMetainfo;
  for (const bool trust : {false, true}) {
    SCOPED_TRACE(trust);
    system_parameters_.trust_unenforced_table_constraints = trust;
    for (const bool rewrites : {false, true}) {
      SCOPED_TRACE(rewrites);
      system_parameters_.enable_experimental_query_rewrites = rewrites;
      const auto details = getTableDetails();
      EXPECT_EQ(metadata, details.key_metainfo);
      ASSERT_GE(details.row_desc.size(), 2u);
      EXPECT_EQ("a", details.row_desc[0].col_name);
      EXPECT_EQ("b", details.row_desc[1].col_name);
      EXPECT_EQ(rewrites && GetParam(), details.__isset.foreign_key_column_ordinals);
      if (rewrites && GetParam()) {
        ASSERT_EQ(1u, details.foreign_key_column_ordinals.size());
        EXPECT_EQ((std::vector<int32_t>{1, 0}),
                  details.foreign_key_column_ordinals.at("child_fk"));
      } else {
        EXPECT_TRUE(details.foreign_key_column_ordinals.empty());
      }
    }
  }
}

TEST_P(ForeignKeyMetadataTest, UnresolvedForeignKeyDoesNotHideChildOrSiblingKey) {
  const auto previous = system_parameters_.enable_experimental_query_rewrites;
  ScopeGuard restore_flag = [&] {
    system_parameters_.enable_experimental_query_rewrites = previous;
  };
  sql("CREATE TABLE constraint_review_parent (id INT, a INT, b INT, "
      "PRIMARY KEY(id), UNIQUE(a,b));");
  sql("CREATE TABLE constraint_review_child (id INT, a INT, b INT, "
      "CONSTRAINT broken_fk FOREIGN KEY(a,b) REFERENCES constraint_review_parent(a,b), "
      "CONSTRAINT good_fk FOREIGN KEY(id) REFERENCES constraint_review_parent(id));");
  auto td = const_cast<TableDescriptor*>(
      getCatalog().getMetadataForTable("constraint_review_child", false));
  const auto original = td->keyMetainfo;
  ScopeGuard restore_metadata = [&] { td->keyMetainfo = original; };
  const auto constraints = getCatalog().getTableConstraints(td);
  ASSERT_EQ(2u, constraints.size());
  for (const bool missing_table : {true, false}) {
    SCOPED_TRACE(missing_table ? "missing table" : "missing second column");
    // Normal DDL rejects either change; simulate a stale catalog declaration.
    td->keyMetainfo = "[]";
    for (auto constraint : constraints) {
      if (constraint.name == "broken_fk") {
        auto& reference = constraint.foreign_key_reference.value();
        if (missing_table) {
          reference.table_name = "constraint_review_missing";
        } else {
          reference.column_names.at(1) = "missing_column";
        }
      }
      td->keyMetainfo = Catalog_Namespace::append_table_constraint_to_key_metainfo(
          td->keyMetainfo, constraint);
    }
    for (const bool rewrites : {false, true}) {
      SCOPED_TRACE(rewrites);
      system_parameters_.enable_experimental_query_rewrites = rewrites;
      TTableDetails details;
      EXPECT_NO_THROW(details = getTableDetails());
      EXPECT_EQ(td->keyMetainfo, details.key_metainfo);
      EXPECT_GE(details.row_desc.size(), 3u);
      EXPECT_EQ(rewrites && GetParam(), details.__isset.foreign_key_column_ordinals);
      if (rewrites && GetParam()) {
        const std::map<std::string, std::vector<int32_t>> expected{{"good_fk", {0}}};
        EXPECT_EQ(expected, details.foreign_key_column_ordinals);
        EXPECT_TRUE(details.__isset.num_rows);
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(TableDetailsEndpoints, ForeignKeyMetadataTest, testing::Bool());

TEST_F(TableConstraintTest, LeftJoinCountDistributionHonorsRowPolicy) {
  sql("CREATE TABLE policy_customers (id INT NOT NULL, PRIMARY KEY(id));");
  sql("CREATE TABLE policy_orders (id INT NOT NULL, customer INT NOT NULL, "
      "FOREIGN KEY(customer) REFERENCES policy_customers(id));");
  sql("INSERT INTO policy_customers VALUES (1), (2), (3), (4);");
  sql("INSERT INTO policy_orders VALUES (10,1), (11,1), (12,2);");
  createTestUser();
  ScopeGuard drop_user = [&] { dropTestUser(); };
  sql("GRANT SELECT ON TABLE policy_customers TO test_user;");
  sql("GRANT SELECT ON TABLE policy_orders TO test_user;");
  sql("CREATE POLICY ON COLUMN policy_customers.id TO test_user VALUES (1,3);");
  login("test_user", "test_pass");
  const auto old_rewrites = system_parameters_.enable_experimental_query_rewrites;
  const auto old_trust = system_parameters_.trust_unenforced_table_constraints;
  ScopeGuard restore = [&] {
    system_parameters_.enable_experimental_query_rewrites = old_rewrites;
    system_parameters_.trust_unenforced_table_constraints = old_trust;
  };
  system_parameters_.trust_unenforced_table_constraints = true;
  for (const bool rewrites : {false, true}) {
    SCOPED_TRACE(rewrites);
    system_parameters_.enable_experimental_query_rewrites = rewrites;
    sqlAndCompareResult(
        "SELECT n, COUNT(*) FROM (SELECT c.id, COUNT(o.id) AS n "
        "FROM policy_customers c LEFT JOIN policy_orders o ON c.id=o.customer "
        "GROUP BY c.id) counts GROUP BY n ORDER BY n;",
        {{i(0), i(1)}, {i(2), i(1)}});
  }
}

TEST_F(TableConstraintTest, ForeignKeyRequiresReferencedTablePrivileges) {
  sql("CREATE TABLE constraint_review_parent (id INT NOT NULL, PRIMARY KEY(id));");
  createTestUser();
  ScopeGuard cleanup = [&] {
    loginAdmin();
    dropTestUser();
  };
  sql("GRANT CREATE TABLE ON DATABASE " + shared::kDefaultDbName + " TO test_user;");
  login("test_user", "test_pass");
  const std::string privilege_error =
      "Referenced table constraint_review_parent does not exist or is not readable with "
      "SELECT.";
  queryAndAssertException(
      "CREATE TABLE constraint_review_child (id INT, FOREIGN KEY(id) "
      "REFERENCES constraint_review_parent(id));",
      privilege_error);
  sql("CREATE TABLE constraint_review_child (id INT);");
  queryAndAssertException(
      "ALTER TABLE constraint_review_child ADD CONSTRAINT child_fk "
      "FOREIGN KEY(id) REFERENCES constraint_review_parent(id);",
      privilege_error);
  loginAdmin();
  sql("GRANT SELECT ON TABLE constraint_review_parent TO test_user;");
  sql("GRANT ALTER ON TABLE constraint_review_parent TO test_user;");
  login("test_user", "test_pass");
  EXPECT_NO_THROW(
      sql("ALTER TABLE constraint_review_child ADD CONSTRAINT child_fk "
          "FOREIGN KEY(id) REFERENCES constraint_review_parent(id);"));
}

class ForeignKeyParentPrivilegeTest : public TableConstraintTest,
                                      public testing::WithParamInterface<bool> {
 protected:
  void SetUp() override {
    TableConstraintTest::SetUp();
    createTestUser();
    sql("CREATE USER fk_parent_owner (password='owner_pass');");
    sql("GRANT ACCESS ON DATABASE " + shared::kDefaultDbName + " TO fk_parent_owner;");
    for (const auto user : {"test_user", "fk_parent_owner"}) {
      sql("GRANT CREATE TABLE ON DATABASE " + shared::kDefaultDbName + " TO " + user +
          ";");
    }
    login("fk_parent_owner", "owner_pass");
    sql("CREATE TABLE parent_privilege (id INT, CONSTRAINT parent_pk PRIMARY KEY(id));");
    login("test_user", "test_pass");
  }

  void TearDown() override {
    TableConstraintTest::TearDown();
    dropTestUser();
    sql("DROP USER IF EXISTS fk_parent_owner;");
    sql("DROP ROLE IF EXISTS fk_parent_role;");
  }

  void grantOnParent(const std::string& privileges) {
    login("fk_parent_owner", "owner_pass");
    sql("GRANT " + privileges + " ON TABLE parent_privilege TO test_user;");
    login("test_user", "test_pass");
  }

  void prepareChild() {
    if (GetParam()) {
      sql("CREATE TABLE child_privilege (id INT);");
    }
  }

  std::string addForeignKey(const std::string& parent = "parent_privilege") const {
    return std::string(GetParam() ? "ALTER TABLE child_privilege ADD "
                                  : "CREATE TABLE child_privilege (id INT, ") +
           "CONSTRAINT child_fk FOREIGN KEY(id) REFERENCES " + parent + "(id)" +
           (GetParam() ? ";" : ");");
  }

  void expectDenied(const std::string& privilege) {
    const auto before = getCatalog().getMetadataForTable("child_privilege", false);
    const auto original_metadata = before ? before->keyMetainfo : std::string{};
    queryAndAssertException(addForeignKey(),
                            privilege == "SELECT"
                                ? "Referenced table parent_privilege does not exist or "
                                  "is not readable with SELECT."
                                : "Current user does not have ALTER privileges on "
                                  "referenced table: parent_privilege");
    const auto after = getCatalog().getMetadataForTable("child_privilege", false);
    if (GetParam()) {
      ASSERT_NE(nullptr, after);
      EXPECT_EQ(original_metadata, after->keyMetainfo);
    } else {
      EXPECT_EQ(nullptr, after);
    }
  }

  void expectForeignKey() {
    const auto td = getCatalog().getMetadataForTable("child_privilege", false);
    ASSERT_NE(nullptr, td);
    const auto constraints = getCatalog().getTableConstraints(td);
    ASSERT_EQ(1u, constraints.size());
    EXPECT_EQ(Catalog_Namespace::TableConstraintType::ForeignKey, constraints[0].type);
    EXPECT_EQ("child_fk", constraints[0].name);
    EXPECT_EQ((std::vector<std::string>{"id"}), constraints[0].column_names);
    ASSERT_TRUE(constraints[0].foreign_key_reference);
    EXPECT_EQ("parent_privilege", constraints[0].foreign_key_reference->table_name);
    EXPECT_EQ((std::vector<std::string>{"id"}),
              constraints[0].foreign_key_reference->column_names);
  }
};

TEST_P(ForeignKeyParentPrivilegeTest, ReportsUnsupportedParentsOnlyWhenReadable) {
  loginAdmin();
  sql("CREATE VIEW parent_view AS SELECT id FROM parent_privilege;");
  sql(getCreateTableQuery(
      ddl_utils::TableType::FOREIGN_TABLE, "parent_foreign", "(id INT)"));
  login("test_user", "test_pass");
  prepareChild();
  for (const std::string parent : {"parent_absent", "parent_view", "parent_foreign"}) {
    queryAndAssertException(
        addForeignKey(parent),
        "Referenced table " + parent + " does not exist or is not readable with SELECT.");
  }
  loginAdmin();
  sql("GRANT SELECT ON VIEW parent_view TO test_user;");
  sql("GRANT SELECT ON TABLE parent_foreign TO test_user;");
  login("test_user", "test_pass");
  queryAndAssertException(addForeignKey("parent_view"),
                          "A foreign key cannot reference view parent_view.");
  queryAndAssertException(addForeignKey("parent_foreign"),
                          "A foreign key cannot reference foreign table parent_foreign.");
}

TEST_P(ForeignKeyParentPrivilegeTest, ReaderCannotBlockOwnerDdl) {
  grantOnParent("SELECT");
  prepareChild();
  expectDenied("ALTER");

  // A rejected declaration must not leave a dependency blocking the parent owner.
  login("fk_parent_owner", "owner_pass");
  EXPECT_NO_THROW(sql("ALTER TABLE parent_privilege DROP CONSTRAINT parent_pk;"));
  EXPECT_NO_THROW(sql("ALTER TABLE parent_privilege RENAME TO renamed_parent;"));
  EXPECT_NO_THROW(sql("DROP TABLE renamed_parent;"));
}

TEST_P(ForeignKeyParentPrivilegeTest, AlterDoesNotReplaceSelect) {
  grantOnParent("ALTER");
  prepareChild();
  expectDenied("SELECT");
}

TEST_P(ForeignKeyParentPrivilegeTest, ExplicitGrantsAllowDependency) {
  grantOnParent("SELECT, ALTER");
  prepareChild();
  sql(addForeignKey());
  expectForeignKey();

  login("fk_parent_owner", "owner_pass");
  queryAndAssertException(
      "ALTER TABLE parent_privilege DROP CONSTRAINT parent_pk;",
      "Cannot drop constraint parent_pk on table parent_privilege because foreign key "
      "child_fk on table child_privilege depends on it.");
  queryAndAssertException(
      "ALTER TABLE parent_privilege RENAME TO renamed_parent;",
      "Cannot rename table parent_privilege because foreign key child_fk on table "
      "child_privilege references it.");
  queryAndAssertException(
      "DROP TABLE parent_privilege;",
      "Cannot drop table parent_privilege because foreign key child_fk on table "
      "child_privilege references it.");
}

TEST_P(ForeignKeyParentPrivilegeTest, RoleGrantsAllowDependency) {
  loginAdmin();
  sql("CREATE ROLE fk_parent_role;");
  sql("GRANT SELECT, ALTER ON TABLE parent_privilege TO fk_parent_role;");
  sql("GRANT fk_parent_role TO test_user;");
  login("test_user", "test_pass");
  prepareChild();
  sql(addForeignKey());
  expectForeignKey();
}

TEST_P(ForeignKeyParentPrivilegeTest, OwnerCanReferenceOwnParent) {
  login("fk_parent_owner", "owner_pass");
  prepareChild();
  sql(addForeignKey());
  expectForeignKey();
}

TEST_P(ForeignKeyParentPrivilegeTest, RevokedAlterPreventsNewDependency) {
  grantOnParent("SELECT, ALTER");
  prepareChild();
  sql(addForeignKey());
  login("fk_parent_owner", "owner_pass");
  sql("REVOKE ALTER ON TABLE parent_privilege FROM test_user;");
  login("test_user", "test_pass");
  expectForeignKey();
  sql("ALTER TABLE child_privilege DROP CONSTRAINT child_fk;");
  if (!GetParam()) {
    sql("DROP TABLE child_privilege;");
  }
  expectDenied("ALTER");
}

TEST_P(ForeignKeyParentPrivilegeTest, SelfReferenceUsesSourcePrivileges) {
  if (GetParam()) {
    sql("CREATE TABLE child_privilege (id INT, manager_id INT, PRIMARY KEY(id));");
    sql("ALTER TABLE child_privilege ADD CONSTRAINT self_fk FOREIGN KEY(manager_id) "
        "REFERENCES child_privilege(id);");
  } else {
    sql("CREATE TABLE child_privilege (id INT, manager_id INT, PRIMARY KEY(id), "
        "CONSTRAINT self_fk FOREIGN KEY(manager_id) REFERENCES child_privilege(id));");
  }
  const auto td = getCatalog().getMetadataForTable("child_privilege", false);
  ASSERT_NE(nullptr, td);
  const auto constraints = getCatalog().getTableConstraints(td);
  ASSERT_EQ(2u, constraints.size());
  ASSERT_TRUE(constraints[1].foreign_key_reference);
  EXPECT_EQ("child_privilege", constraints[1].foreign_key_reference->table_name);
}

TEST_P(ForeignKeyParentPrivilegeTest, SelfReferenceRequiresSourcePrivileges) {
  std::string statement;
  if (GetParam()) {
    login("fk_parent_owner", "owner_pass");
    sql("CREATE TABLE child_privilege (id INT, manager_id INT, PRIMARY KEY(id));");
    sql("GRANT SELECT ON TABLE child_privilege TO test_user;");
    const auto td = getCatalog().getMetadataForTable("child_privilege", false);
    ASSERT_NE(nullptr, td);
    const auto original_metadata = td->keyMetainfo;
    statement =
        "ALTER TABLE child_privilege ADD CONSTRAINT self_fk "
        "FOREIGN KEY(manager_id) REFERENCES child_privilege(id);";
    login("test_user", "test_pass");
    queryAndAssertException(
        statement,
        "Current user does not have the privilege to alter table: child_privilege");
    const auto after = getCatalog().getMetadataForTable("child_privilege", false);
    ASSERT_NE(nullptr, after);
    EXPECT_EQ(original_metadata, after->keyMetainfo);
    login("fk_parent_owner", "owner_pass");
    sql("GRANT ALTER ON TABLE child_privilege TO test_user;");
  } else {
    loginAdmin();
    sql("REVOKE CREATE TABLE ON DATABASE " + shared::kDefaultDbName + " FROM test_user;");
    statement =
        "CREATE TABLE child_privilege (id INT, manager_id INT, PRIMARY KEY(id), "
        "CONSTRAINT self_fk FOREIGN KEY(manager_id) "
        "REFERENCES child_privilege(id));";
    login("test_user", "test_pass");
    queryAndAssertException(
        statement,
        "Table child_privilege will not be created. User has no create privileges.");
    EXPECT_EQ(nullptr, getCatalog().getMetadataForTable("child_privilege", false));
    loginAdmin();
    sql("GRANT CREATE TABLE ON DATABASE " + shared::kDefaultDbName + " TO test_user;");
  }

  // The same declaration must succeed when only the missing source privilege changes.
  login("test_user", "test_pass");
  sql(statement);
  const auto td = getCatalog().getMetadataForTable("child_privilege", false);
  ASSERT_NE(nullptr, td);
  const auto constraints = getCatalog().getTableConstraints(td);
  ASSERT_EQ(2u, constraints.size());
  EXPECT_EQ(Catalog_Namespace::TableConstraintType::PrimaryKey, constraints[0].type);
  EXPECT_EQ(Catalog_Namespace::TableConstraintType::ForeignKey, constraints[1].type);
  EXPECT_EQ("self_fk", constraints[1].name);
  EXPECT_EQ((std::vector<std::string>{"manager_id"}), constraints[1].column_names);
  ASSERT_TRUE(constraints[1].foreign_key_reference);
  EXPECT_EQ("child_privilege", constraints[1].foreign_key_reference->table_name);
  EXPECT_EQ((std::vector<std::string>{"id"}),
            constraints[1].foreign_key_reference->column_names);
}

INSTANTIATE_TEST_SUITE_P(CreateAndAlter, ForeignKeyParentPrivilegeTest, testing::Bool());

class ForeignKeyColumnPrivilegeTest : public TableConstraintTest,
                                      public testing::WithParamInterface<bool> {
 protected:
  void SetUp() override {
    TableConstraintTest::SetUp();
    saved_column_level_security_ = g_enable_column_level_security;
    g_enable_column_level_security = true;
    sql("CREATE TABLE fk_privilege_parent (id INT NOT NULL, other INT, PRIMARY "
        "KEY(id));");
    createTestUser();
    sql("GRANT CREATE TABLE ON DATABASE " + shared::kDefaultDbName + " TO test_user;");
    login("test_user", "test_pass");
    if (GetParam()) {
      sql("CREATE TABLE fk_privilege_child (id INT);");
    }
  }

  void TearDown() override {
    ScopeGuard restore = [&] {
      g_enable_column_level_security = saved_column_level_security_;
    };
    loginAdmin();
    sql("DROP TABLE IF EXISTS fk_privilege_child;");
    sql("DROP TABLE IF EXISTS fk_privilege_parent;");
    dropTestUser();
    TableConstraintTest::TearDown();
  }

  void grantOnParent(const std::string& privilege) {
    loginAdmin();
    sql("GRANT " + privilege + " ON TABLE fk_privilege_parent TO test_user;");
    login("test_user", "test_pass");
  }

  std::string addForeignKey() const {
    return std::string(GetParam() ? "ALTER TABLE fk_privilege_child ADD "
                                  : "CREATE TABLE fk_privilege_child (id INT, ") +
           "CONSTRAINT child_fk FOREIGN KEY(id) REFERENCES fk_privilege_parent(id)" +
           (GetParam() ? ";" : ");");
  }

  void expectDenied() {
    queryAndAssertException(addForeignKey(),
                            "Referenced table fk_privilege_parent does not exist or is "
                            "not readable with SELECT.");
    loginAdmin();
    const auto td = getCatalog().getMetadataForTable("fk_privilege_child", false);
    if (GetParam()) {
      ASSERT_NE(nullptr, td);
      EXPECT_TRUE(getCatalog().getTableConstraints(td).empty());
    } else {
      EXPECT_EQ(nullptr, td);
    }
  }

 private:
  bool saved_column_level_security_{};
};

TEST_P(ForeignKeyColumnPrivilegeTest, NoPrivilegeOnReferencedTable) {
  expectDenied();
}

TEST_P(ForeignKeyColumnPrivilegeTest, TableLevelSelectAndAlter) {
  grantOnParent("ALTER");
  grantOnParent("SELECT");
  sql(addForeignKey());
  loginAdmin();
  const auto td = getCatalog().getMetadataForTable("fk_privilege_child", false);
  ASSERT_NE(nullptr, td);
  const auto constraints = getCatalog().getTableConstraints(td);
  ASSERT_EQ(1u, constraints.size());
  EXPECT_EQ(Catalog_Namespace::TableConstraintType::ForeignKey, constraints[0].type);
}

TEST_P(ForeignKeyColumnPrivilegeTest, SelectOnReferencedColumnOnly) {
  grantOnParent("ALTER");
  grantOnParent("SELECT (id)");
  expectDenied();
}

TEST_P(ForeignKeyColumnPrivilegeTest, SelectOnUnreferencedColumnOnly) {
  grantOnParent("ALTER");
  grantOnParent("SELECT (other)");
  expectDenied();
}

INSTANTIATE_TEST_SUITE_P(CreateAndAlter, ForeignKeyColumnPrivilegeTest, testing::Bool());

class RejectedDropColumnTest : public CreateAndDropTableDdlTest,
                               public testing::WithParamInterface<std::string> {
 protected:
  void SetUp() override {
    CreateAndDropTableDdlTest::SetUp();
    saved_column_security_ = g_enable_column_level_security;
    g_enable_column_level_security = true;
    sql("DROP TABLE IF EXISTS rejected_drop;");
    sql("CREATE TABLE rejected_drop (region TEXT, id INT NOT NULL, spare INT, " +
        GetParam() + ")" + (sharded() ? " WITH (SHARD_COUNT=2)" : "") + ";");
    sql("INSERT INTO rejected_drop VALUES('EU',1,10),('US',2,20),('US',3,30);");
    createTestUser();
  }

  void TearDown() override {
    loginAdmin();
    sql("DROP TABLE IF EXISTS rejected_drop;");
    dropTestUser();
    g_enable_column_level_security = saved_column_security_;
    CreateAndDropTableDdlTest::TearDown();
  }

  bool sharded() const { return GetParam() == "SHARD KEY(id)"; }

  void rejectDrop() {
    queryAndAssertPartialException(
        "ALTER TABLE rejected_drop DROP COLUMN region, id;",
        sharded() ? "Dropping sharding column id is not supported"
                  : "Cannot drop column rejected_drop.id because constraint");
  }

  void expectColumnCountsUnchanged() {
    const auto& catalog = getCatalog();
    const auto table = catalog.getMetadataForTable("rejected_drop", false);
    auto tables = catalog.getPhysicalTablesDescriptors(table, false);
    if (sharded()) {
      tables.push_back(table);
    }
    for (const auto td : tables) {
      ASSERT_NE(nullptr, catalog.getMetadataForColumn(td->tableId, "region"));
      ASSERT_NE(nullptr, catalog.getMetadataForColumn(td->tableId, "id"));
      ASSERT_NE(nullptr, catalog.getMetadataForColumn(td->tableId, "spare"));
      auto& sqlite = getCatalog().getSqliteConnector();
      sqlite.query("SELECT ncolumns FROM mapd_tables WHERE tableid=" +
                   std::to_string(td->tableId));
      ASSERT_EQ(sqlite.getData<int>(0, 0), td->nColumns);
    }
  }

 private:
  bool saved_column_security_{};
};

TEST_P(RejectedDropColumnTest, PreservesRowPolicyAndColumnCounts) {
  sql("GRANT SELECT ON TABLE rejected_drop TO test_user;");
  sql("CREATE POLICY ON COLUMN rejected_drop.region TO test_user VALUES ('EU');");
  login("test_user", "test_pass");
  sqlAndCompareResult("SELECT COUNT(*) FROM rejected_drop;", {{int64_t(1)}});
  loginAdmin();
  TQueryResult before;
  sql(before, "SHOW POLICIES test_user;");
  ASSERT_EQ(1u, before.row_set.columns.at(0).data.str_col.size());

  rejectDrop();

  expectColumnCountsUnchanged();
  TQueryResult after;
  sql(after, "SHOW POLICIES test_user;");
  EXPECT_EQ(before.row_set, after.row_set);
  login("test_user", "test_pass");
  sqlAndCompareResult("SELECT COUNT(*) FROM rejected_drop;", {{int64_t(1)}});
}

TEST_P(RejectedDropColumnTest, PreservesColumnSelectPrivilege) {
  sql("GRANT SELECT (region) ON TABLE rejected_drop TO test_user;");
  login("test_user", "test_pass");
  sqlAndCompareResult("SELECT region FROM rejected_drop ORDER BY region;",
                      {{"EU"}, {"US"}, {"US"}});
  loginAdmin();

  rejectDrop();

  login("test_user", "test_pass");
  sqlAndCompareResult("SELECT region FROM rejected_drop ORDER BY region;",
                      {{"EU"}, {"US"}, {"US"}});
}

TEST_P(RejectedDropColumnTest, AllowsSubsequentValidDrops) {
  rejectDrop();
  ASSERT_NO_FATAL_FAILURE(expectColumnCountsUnchanged());
  sql("ALTER TABLE rejected_drop DROP COLUMN region;");
  sql("ALTER TABLE rejected_drop DROP COLUMN spare;");
  sqlAndCompareResult("SELECT id FROM rejected_drop ORDER BY id;",
                      {{int64_t(1)}, {int64_t(2)}, {int64_t(3)}});
}

INSTANTIATE_TEST_SUITE_P(ProtectedColumns,
                         RejectedDropColumnTest,
                         testing::Values("PRIMARY KEY(id)",
                                         "UNIQUE(id)",
                                         "SHARD KEY(id)"));

TEST_F(TableConstraintTest, ForeignTablesRejectAlterConstraints) {
  sql(getCreateTableQuery(
      ddl_utils::TableType::FOREIGN_TABLE, "constraint_review_parent", "(id INT)"));
  EXPECT_ANY_THROW(
      sql("ALTER TABLE constraint_review_parent ADD CONSTRAINT key_unique UNIQUE(id);"));
  EXPECT_ANY_THROW(
      sql("ALTER TABLE constraint_review_parent DROP CONSTRAINT key_unique;"));
}

TEST_F(TableConstraintTest, ViewsRejectAlterConstraints) {
  sql("CREATE TABLE constraint_review_parent (id INT);");
  sql("CREATE VIEW constraint_review_view AS SELECT id FROM constraint_review_parent;");
  EXPECT_ANY_THROW(
      sql("ALTER TABLE constraint_review_view ADD CONSTRAINT view_uq UNIQUE(id);"));
  EXPECT_ANY_THROW(sql("ALTER TABLE constraint_review_view DROP CONSTRAINT view_uq;"));
}

TEST_F(TableConstraintTest, AlterConstraintsRequireAlterPrivilege) {
  sql("CREATE TABLE constraint_review_parent (id INT NOT NULL, "
      "CONSTRAINT parent_pk PRIMARY KEY(id));");
  createTestUser();
  ScopeGuard cleanup = [&] {
    loginAdmin();
    dropTestUser();
  };
  sql("GRANT CREATE TABLE ON DATABASE " + shared::kDefaultDbName + " TO test_user;");
  login("test_user", "test_pass");
  const std::string privilege_error =
      "Current user does not have the privilege to alter table: constraint_review_parent";
  queryAndAssertException(
      "ALTER TABLE constraint_review_parent ADD CONSTRAINT parent_uq UNIQUE(id);",
      privilege_error);
  queryAndAssertException(
      "ALTER TABLE constraint_review_parent DROP CONSTRAINT parent_pk;", privilege_error);
  sql("CREATE TABLE constraint_review_child (id INT NOT NULL);");
  loginAdmin();
  sql("REVOKE ALTER ON TABLE constraint_review_child FROM test_user;");
  login("test_user", "test_pass");
  sql("ALTER TABLE constraint_review_child ADD COLUMN spare INT;");
  EXPECT_NO_THROW(sql(
      "ALTER TABLE constraint_review_child ADD CONSTRAINT child_pk PRIMARY KEY(id);"));
  EXPECT_NO_THROW(sql("ALTER TABLE constraint_review_child DROP CONSTRAINT child_pk;"));
}

TEST_F(TableConstraintTest, PrimaryKeyNullability) {
  sql("CREATE TABLE constraint_review_parent (id INT, PRIMARY KEY(id));");
  const auto td = getCatalog().getMetadataForTable("constraint_review_parent", false);
  EXPECT_TRUE(
      getCatalog().getMetadataForColumn(td->tableId, "id")->columnType.get_notnull());
  EXPECT_ANY_THROW(sql("INSERT INTO constraint_review_parent VALUES(NULL);"));
  sql("CREATE TABLE constraint_review_child (id TEXT);");
  EXPECT_ANY_THROW(sql("ALTER TABLE constraint_review_child ADD PRIMARY KEY(id);"));
  sql("ALTER TABLE constraint_review_child ALTER COLUMN id TYPE INT NOT NULL;");
  EXPECT_NO_THROW(sql("ALTER TABLE constraint_review_child ADD PRIMARY KEY(id);"));
}

TEST_F(TableConstraintTest, MalformedMetadataIncludesTableName) {
  sql("CREATE TABLE constraint_review_parent (id INT);");
  auto td = const_cast<TableDescriptor*>(
      getCatalog().getMetadataForTable("constraint_review_parent", false));
  const auto original = td->keyMetainfo;
  ScopeGuard restore = [&] { td->keyMetainfo = original; };
  for (
      const auto metadata :
      {"not json",
       R"([{"type":42}])",
       R"([{"type":"UNIQUE"}])",
       R"([{"type":"UNIQUE","columns":"id"}])",
       R"([{"type":"UNIQUE","columns":["id",42]}])",
       R"([{"type":"UNIQUE","columns":["id"],"name":42}])",
       R"([{"type":"UNIQUE","columns":["id"],"enforced":0}])",
       R"([{"type":"FOREIGN KEY","columns":["id"],"foreign_table":42,"foreign_columns":["id"]}])",
       R"([{"type":"FOREIGN KEY","columns":["id"],"foreign_table":"parent","foreign_columns":["id",null]}])"}) {
    SCOPED_TRACE(metadata);
    td->keyMetainfo = metadata;
    try {
      getCatalog().getTableConstraints(td);
      FAIL() << "Malformed constraint metadata was accepted";
    } catch (const std::runtime_error& e) {
      EXPECT_NE(std::string::npos, std::string(e.what()).find(td->tableName));
    }
  }
}

TEST_F(TableConstraintTest, ArchivePreservesConstraintsAndSelfReference) {
  sql("CREATE TABLE constraint_review_parent (id INT, parent_id INT, "
      "PRIMARY KEY(id), UNIQUE(parent_id), FOREIGN KEY(parent_id) REFERENCES "
      "constraint_review_parent(id));");
  sql("INSERT INTO constraint_review_parent VALUES(1,1);");
  const auto archive =
      bf::absolute(bf::path(BASE_PATH) / "constraint_review.dump").string();
  ScopeGuard cleanup = [&] { bf::remove_all(archive); };
  sql("DUMP TABLE constraint_review_parent TO '" + archive +
      "' WITH (COMPRESSION='none');");
  sql("RESTORE TABLE constraint_review_child FROM '" + archive +
      "' WITH (COMPRESSION='none');");
  const auto td = getCatalog().getMetadataForTable("constraint_review_child", false);
  const auto constraints = getCatalog().getTableConstraints(td);
  ASSERT_EQ(size_t(3), constraints.size());
  ASSERT_TRUE(constraints.back().foreign_key_reference);
  EXPECT_EQ("constraint_review_child",
            constraints.back().foreign_key_reference->table_name);
  sqlAndCompareResult("SELECT id, parent_id FROM constraint_review_child;",
                      {{int64_t(1), int64_t(1)}});
}

class TableConstraintArchiveTest
    : public TableConstraintTest,
      public testing::WithParamInterface<std::tuple<bool, std::string>> {};

TEST_P(TableConstraintArchiveTest, ExternalReferencesDoNotFollowSingleTableArchive) {
  const auto& [sharded, destination] = GetParam();
  sql("CREATE TABLE constraint_archive_parent (id INT, PRIMARY KEY(id));");
  sql(std::string("CREATE TABLE constraint_archive_child ("
                  "id INT, parent_id INT, manager_id INT, code INT, "
                  "CONSTRAINT child_pk PRIMARY KEY(id), "
                  "CONSTRAINT child_uq UNIQUE(code), "
                  "CONSTRAINT child_parent_fk FOREIGN KEY(parent_id) "
                  "REFERENCES constraint_archive_parent(id), "
                  "CONSTRAINT child_manager_fk FOREIGN KEY(manager_id) "
                  "REFERENCES constraint_archive_child(id)") +
      (sharded ? ", SHARD KEY(id)) WITH (SHARD_COUNT=2);" : ");"));
  sql("INSERT INTO constraint_archive_parent VALUES(1),(2);");
  sql("INSERT INTO constraint_archive_child VALUES(7,1,7,70),(8,2,7,80);");

  const auto& source_catalog = getCatalog();
  const auto source =
      source_catalog.getMetadataForTable("constraint_archive_child", false);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(size_t(4), source_catalog.getTableConstraints(source).size());
  const auto source_keys = source->keyMetainfo;
  const auto source_ddl = source_catalog.dumpCreateTable(source, false);
  EXPECT_NE(std::string::npos, source_ddl.find("REFERENCES constraint_archive_parent"));

  const auto archive =
      bf::absolute(bf::path(BASE_PATH) / "constraint_external_reference.dump").string();
  const bool other_database = destination == "other_database";
  ScopeGuard cleanup = [&] {
    loginAdmin();
    if (other_database) {
      sql("DROP DATABASE IF EXISTS constraint_archive_destination;");
    }
    bf::remove_all(archive);
  };
  sql("DUMP TABLE constraint_archive_child TO '" + archive +
      "' WITH (COMPRESSION='none');");
  EXPECT_EQ(source_keys, source->keyMetainfo);
  EXPECT_EQ(source_ddl, source_catalog.dumpCreateTable(source, false));

  if (destination == "parent_missing") {
    sql("DROP TABLE constraint_archive_child;");
    sql("DROP TABLE constraint_archive_parent;");
  } else if (other_database) {
    sql("CREATE DATABASE constraint_archive_destination;");
    login(getCurrentUser().userName, "", "constraint_archive_destination");
  }

  // The target name differs from the source so retained self references must
  // be rewritten, while external references must be absent in every destination.
  ASSERT_NO_THROW(sql("RESTORE TABLE constraint_archive_restored FROM '" + archive +
                      "' WITH (COMPRESSION='none');"));
  sqlAndCompareResult(
      "SELECT id, parent_id, manager_id, code FROM constraint_archive_restored "
      "ORDER BY id;",
      {{i(7), i(1), i(7), i(70)}, {i(8), i(2), i(7), i(80)}});
  const auto& catalog = getCatalog();
  const auto restored = catalog.getMetadataForTable("constraint_archive_restored", false);
  ASSERT_NE(nullptr, restored);
  EXPECT_EQ(sharded ? 2 : 0, restored->nShards);
  const auto constraints = catalog.getTableConstraints(restored);
  ASSERT_EQ(size_t(3), constraints.size());
  EXPECT_EQ(Catalog_Namespace::TableConstraintType::PrimaryKey, constraints[0].type);
  EXPECT_EQ("child_pk", constraints[0].name);
  EXPECT_EQ((std::vector<std::string>{"id"}), constraints[0].column_names);
  EXPECT_EQ(Catalog_Namespace::TableConstraintType::Unique, constraints[1].type);
  EXPECT_EQ("child_uq", constraints[1].name);
  EXPECT_EQ((std::vector<std::string>{"code"}), constraints[1].column_names);
  EXPECT_EQ(Catalog_Namespace::TableConstraintType::ForeignKey, constraints[2].type);
  EXPECT_EQ("child_manager_fk", constraints[2].name);
  EXPECT_EQ((std::vector<std::string>{"manager_id"}), constraints[2].column_names);
  ASSERT_TRUE(constraints[2].foreign_key_reference);
  EXPECT_EQ("constraint_archive_restored",
            constraints[2].foreign_key_reference->table_name);
  EXPECT_EQ((std::vector<std::string>{"id"}),
            constraints[2].foreign_key_reference->column_names);
  for (const auto& constraint : constraints) {
    EXPECT_FALSE(constraint.enforced);
  }
  for (const auto shard : catalog.getPhysicalTablesDescriptors(restored, false)) {
    EXPECT_EQ(size_t(3), catalog.getTableConstraints(shard).size());
  }
}

INSTANTIATE_TEST_SUITE_P(Destinations,
                         TableConstraintArchiveTest,
                         testing::Combine(testing::Bool(),
                                          testing::Values("parent_present",
                                                          "parent_missing",
                                                          "other_database")));

TEST_F(TableConstraintTest, InlineTableConstraintsMatchAlterTableMetadata) {
  sql("DROP TABLE IF EXISTS test_child_inline;");
  sql("DROP TABLE IF EXISTS test_child_alter;");
  sql("DROP TABLE IF EXISTS test_parent;");

  sql("CREATE TABLE test_parent ("
      "id INTEGER, "
      "code INTEGER, "
      "CONSTRAINT test_parent_pk PRIMARY KEY (id), "
      "CONSTRAINT test_parent_code_unique UNIQUE (code));");
  sql("CREATE TABLE test_child_inline ("
      "id INTEGER, "
      "parent_code INTEGER, "
      "CONSTRAINT test_child_fk FOREIGN KEY (parent_code) "
      "REFERENCES test_parent (code));");
  sql("CREATE TABLE test_child_alter (id INTEGER, parent_code INTEGER);");
  sql("ALTER TABLE test_child_alter ADD CONSTRAINT test_child_fk "
      "FOREIGN KEY (parent_code) REFERENCES test_parent (code);");

  const auto& catalog = getCatalog();
  const auto inline_td = catalog.getMetadataForTable("test_child_inline", false);
  const auto alter_td = catalog.getMetadataForTable("test_child_alter", false);
  ASSERT_NE(nullptr, inline_td);
  ASSERT_NE(nullptr, alter_td);

  const auto inline_constraints = catalog.getTableConstraints(inline_td);
  const auto alter_constraints = catalog.getTableConstraints(alter_td);
  ASSERT_EQ(size_t(1), inline_constraints.size());
  ASSERT_EQ(size_t(1), alter_constraints.size());

  const auto& inline_fk = inline_constraints.front();
  const auto& alter_fk = alter_constraints.front();
  EXPECT_EQ(Catalog_Namespace::TableConstraintType::ForeignKey, inline_fk.type);
  EXPECT_EQ(alter_fk.type, inline_fk.type);
  EXPECT_EQ(alter_fk.name, inline_fk.name);
  EXPECT_EQ(alter_fk.column_names, inline_fk.column_names);
  EXPECT_EQ(alter_fk.enforced, inline_fk.enforced);
  ASSERT_TRUE(inline_fk.foreign_key_reference);
  ASSERT_TRUE(alter_fk.foreign_key_reference);
  EXPECT_EQ(alter_fk.foreign_key_reference->table_name,
            inline_fk.foreign_key_reference->table_name);
  EXPECT_EQ(alter_fk.foreign_key_reference->column_names,
            inline_fk.foreign_key_reference->column_names);
  EXPECT_EQ(catalog.getForeignKeyColumnOrdinals(alter_td),
            catalog.getForeignKeyColumnOrdinals(inline_td));
  EXPECT_FALSE(catalog.getForeignKeyColumnOrdinals(inline_td).empty());
}

TEST_F(TableConstraintTest, InlineForeignKeyRejectsNonUniqueReference) {
  sql("DROP TABLE IF EXISTS test_child_bad_fk;");
  sql("DROP TABLE IF EXISTS test_parent_without_key;");
  sql("CREATE TABLE test_parent_without_key (id INTEGER, code INTEGER);");

  EXPECT_ANY_THROW(
      sql("CREATE TABLE test_child_bad_fk ("
          "id INTEGER, "
          "parent_code INTEGER, "
          "CONSTRAINT test_child_bad_fk_ref FOREIGN KEY (parent_code) "
          "REFERENCES test_parent_without_key (code));"));
  EXPECT_EQ(nullptr, getCatalog().getMetadataForTable("test_child_bad_fk", false));
}

TEST_F(TableConstraintTest, ForeignKeyRejectsMismatchedColumnTypes) {
  sql("DROP TABLE IF EXISTS test_mismatched_fk_child_alter;");
  sql("DROP TABLE IF EXISTS test_mismatched_fk_child_inline;");
  sql("DROP TABLE IF EXISTS test_mismatched_fk_parent;");
  sql("CREATE TABLE test_mismatched_fk_parent ("
      "id INTEGER NOT NULL, "
      "CONSTRAINT test_mismatched_fk_parent_pk PRIMARY KEY (id));");

  EXPECT_ANY_THROW(
      sql("CREATE TABLE test_mismatched_fk_child_inline ("
          "parent_id BIGINT, "
          "CONSTRAINT test_mismatched_fk_child_inline_fk FOREIGN KEY (parent_id) "
          "REFERENCES test_mismatched_fk_parent (id));"));
  EXPECT_EQ(nullptr,
            getCatalog().getMetadataForTable("test_mismatched_fk_child_inline", false));

  sql("CREATE TABLE test_mismatched_fk_child_alter (parent_id BIGINT);");
  EXPECT_ANY_THROW(
      sql("ALTER TABLE test_mismatched_fk_child_alter ADD CONSTRAINT "
          "test_mismatched_fk_child_alter_fk FOREIGN KEY (parent_id) "
          "REFERENCES test_mismatched_fk_parent (id);"));

  sql("DROP TABLE test_mismatched_fk_child_alter;");
  sql("DROP TABLE test_mismatched_fk_parent;");
}

TEST_F(TableConstraintTest, InlineCompositeForeignKeyResolvesReferenceOrdinals) {
  sql("DROP TABLE IF EXISTS test_composite_child;");
  sql("DROP TABLE IF EXISTS test_composite_parent;");

  sql("CREATE TABLE test_composite_parent ("
      "tenant_id INTEGER, "
      "code INTEGER, "
      "label TEXT ENCODING DICT(32), "
      "CONSTRAINT test_composite_parent_unique UNIQUE (tenant_id, code));");
  sql("CREATE TABLE test_composite_child ("
      "child_id INTEGER, "
      "tenant_id INTEGER, "
      "parent_code INTEGER, "
      "CONSTRAINT test_composite_child_fk FOREIGN KEY (tenant_id, parent_code) "
      "REFERENCES test_composite_parent (tenant_id, code));");

  const auto& catalog = getCatalog();
  const auto child_td = catalog.getMetadataForTable("test_composite_child", false);
  ASSERT_NE(nullptr, child_td);
  const auto child_constraints = catalog.getTableConstraints(child_td);
  ASSERT_EQ(size_t(1), child_constraints.size()) << child_td->keyMetainfo;

  const auto& fk = child_constraints.front();
  EXPECT_EQ(Catalog_Namespace::TableConstraintType::ForeignKey, fk.type);
  EXPECT_EQ((std::vector<std::string>{"tenant_id", "parent_code"}), fk.column_names);
  ASSERT_TRUE(fk.foreign_key_reference);
  EXPECT_EQ("test_composite_parent", fk.foreign_key_reference->table_name);
  EXPECT_EQ((std::vector<std::string>{"tenant_id", "code"}),
            fk.foreign_key_reference->column_names);
  EXPECT_EQ((std::vector<int32_t>{0, 1}),
            catalog.getForeignKeyColumnOrdinals(child_td).at(*fk.name));
  EXPECT_EQ(std::string::npos, child_td->keyMetainfo.find("foreign_column_ordinals"));
}

TEST_F(TableConstraintTest, InlineSelfReferentialForeignKeyUsesInlineKey) {
  sql("DROP TABLE IF EXISTS test_self_referencing;");

  sql("CREATE TABLE test_self_referencing ("
      "id INTEGER, "
      "parent_id INTEGER, "
      "CONSTRAINT test_self_referencing_pk PRIMARY KEY (id), "
      "CONSTRAINT test_self_referencing_fk FOREIGN KEY (parent_id) "
      "REFERENCES test_self_referencing (id));");

  const auto& catalog = getCatalog();
  const auto td = catalog.getMetadataForTable("test_self_referencing", false);
  ASSERT_NE(nullptr, td);
  const auto constraints = catalog.getTableConstraints(td);
  ASSERT_EQ(size_t(2), constraints.size()) << td->keyMetainfo;

  bool saw_pk = false;
  bool saw_fk = false;
  for (const auto& constraint : constraints) {
    if (constraint.type == Catalog_Namespace::TableConstraintType::PrimaryKey) {
      saw_pk = true;
      EXPECT_EQ(std::vector<std::string>{"id"}, constraint.column_names);
      EXPECT_FALSE(constraint.foreign_key_reference);
    } else if (constraint.type == Catalog_Namespace::TableConstraintType::ForeignKey) {
      saw_fk = true;
      EXPECT_EQ(std::vector<std::string>{"parent_id"}, constraint.column_names);
      ASSERT_TRUE(constraint.foreign_key_reference);
      EXPECT_EQ("test_self_referencing", constraint.foreign_key_reference->table_name);
      EXPECT_EQ(std::vector<std::string>{"id"},
                constraint.foreign_key_reference->column_names);
      EXPECT_EQ(std::vector<int32_t>{0},
                catalog.getForeignKeyColumnOrdinals(td).at(*constraint.name));
    }
  }
  EXPECT_TRUE(saw_pk);
  EXPECT_TRUE(saw_fk);
}

TEST_F(TableConstraintTest, ConstraintDependenciesRejectDestructiveDdl) {
  sql("DROP TABLE IF EXISTS test_constraint_dependency_child;");
  sql("DROP TABLE IF EXISTS test_constraint_dependency_parent;");

  sql("CREATE TABLE test_constraint_dependency_parent ("
      "prefix INTEGER, id INTEGER NOT NULL, payload INTEGER, "
      "CONSTRAINT test_constraint_dependency_parent_pk PRIMARY KEY (id));");
  sql("CREATE TABLE test_constraint_dependency_child ("
      "id INTEGER, parent_id INTEGER NOT NULL, payload INTEGER, "
      "CONSTRAINT test_constraint_dependency_child_fk FOREIGN KEY (parent_id) "
      "REFERENCES test_constraint_dependency_parent (id));");

  EXPECT_ANY_THROW(sql("DROP TABLE test_constraint_dependency_parent;"));
  EXPECT_ANY_THROW(
      sql("ALTER TABLE test_constraint_dependency_parent "
          "RENAME TO test_constraint_dependency_parent_renamed;"));
  EXPECT_ANY_THROW(
      sql("ALTER TABLE test_constraint_dependency_parent "
          "RENAME COLUMN id TO renamed_id;"));
  EXPECT_ANY_THROW(sql("ALTER TABLE test_constraint_dependency_parent DROP COLUMN id;"));
  EXPECT_ANY_THROW(
      sql("ALTER TABLE test_constraint_dependency_child "
          "RENAME COLUMN parent_id TO renamed_parent_id;"));
  EXPECT_ANY_THROW(
      sql("ALTER TABLE test_constraint_dependency_child DROP COLUMN parent_id;"));
  // Referenced positions are derived from names after a schema change.
  EXPECT_NO_THROW(
      sql("ALTER TABLE test_constraint_dependency_parent DROP COLUMN prefix;"));

  // Columns outside every key remain ordinary schema fields.
  EXPECT_NO_THROW(
      sql("ALTER TABLE test_constraint_dependency_parent "
          "RENAME COLUMN payload TO renamed_payload;"));
  EXPECT_NO_THROW(
      sql("ALTER TABLE test_constraint_dependency_parent "
          "RENAME COLUMN renamed_payload TO payload;"));
  EXPECT_NO_THROW(
      sql("ALTER TABLE test_constraint_dependency_parent DROP COLUMN payload;"));

  sql("DROP TABLE test_constraint_dependency_child;");
  sql("DROP TABLE test_constraint_dependency_parent;");
}

TEST_F(TableConstraintTest, SelfReferentialConstraintAllowsTableDrop) {
  sql("DROP TABLE IF EXISTS test_self_constraint_drop;");
  sql("CREATE TABLE test_self_constraint_drop ("
      "id INTEGER NOT NULL, parent_id INTEGER, "
      "CONSTRAINT test_self_constraint_drop_pk PRIMARY KEY (id), "
      "CONSTRAINT test_self_constraint_drop_fk FOREIGN KEY (parent_id) "
      "REFERENCES test_self_constraint_drop (id));");
  EXPECT_NO_THROW(sql("DROP TABLE test_self_constraint_drop;"));
}

class SelfReferencingRenameTest : public TableConstraintTest,
                                  public testing::WithParamInterface<bool> {
 protected:
  void SetUp() override {
    TableConstraintTest::SetUp();
    sql(std::string("CREATE TABLE emp (id INT NOT NULL, manager INT, PRIMARY KEY(id), "
                    "CONSTRAINT emp_mgr_fkey FOREIGN KEY(manager) REFERENCES emp(id)") +
        (GetParam() ? ", SHARD KEY(id)) WITH (SHARD_COUNT=2);" : ");"));
    sql("INSERT INTO emp VALUES (1,1),(2,1);");
  }

  void expectRenameRejected(const std::string& query) {
    auto& catalog = getCatalog();
    const auto td = catalog.getMetadataForTable("emp", false);
    ASSERT_NE(nullptr, td);
    auto tables = catalog.getPhysicalTablesDescriptors(td, false);
    if (GetParam()) {
      tables.push_back(td);
    }
    std::vector<std::tuple<int, std::string, std::string>> original;
    for (const auto table : tables) {
      original.emplace_back(table->tableId, table->tableName, table->keyMetainfo);
    }

    queryAndAssertException(
        query,
        "Renaming table emp with self-referencing foreign key emp_mgr_fkey is not "
        "supported. Drop the constraint before renaming and recreate it afterward.");

    EXPECT_EQ(nullptr, catalog.getMetadataForTable("staff", false));
    for (const auto& [id, name, keys] : original) {
      const auto table = catalog.getMetadataForTable(id, false);
      ASSERT_NE(nullptr, table);
      EXPECT_EQ(name, table->tableName);
      EXPECT_EQ(keys, table->keyMetainfo);
      auto& sqlite = catalog.getSqliteConnector();
      sqlite.query(
          "SELECT name, key_metainfo FROM mapd_table_key_metadata WHERE tableid=" +
          std::to_string(id));
      ASSERT_EQ(size_t(1), sqlite.getNumRows());
      EXPECT_EQ(name, sqlite.getData<std::string>(0, 0));
      EXPECT_EQ(keys, sqlite.getData<std::string>(0, 1));
    }
    sqlAndCompareResult("SELECT id, manager FROM emp ORDER BY id;",
                        {{i(1), i(1)}, {i(2), i(1)}});
  }
};

TEST_P(SelfReferencingRenameTest, AlterTableExplainsRestrictionWithoutChangingMetadata) {
  expectRenameRejected("ALTER TABLE emp RENAME TO staff;");
}

TEST_P(SelfReferencingRenameTest, RenameTableExplainsRestrictionWithoutChangingMetadata) {
  expectRenameRejected("RENAME TABLE emp TO staff;");
}

TEST_P(SelfReferencingRenameTest, BatchRenameRejectsBeforeChangingAnyTable) {
  sql("CREATE TABLE unrelated (id INT);");
  sql("INSERT INTO unrelated VALUES (3);");
  const auto id = getCatalog().getMetadataForTable("unrelated", false)->tableId;
  expectRenameRejected("RENAME TABLE unrelated TO moved, emp TO staff;");
  const auto td = getCatalog().getMetadataForTable("unrelated", false);
  ASSERT_NE(nullptr, td);
  EXPECT_EQ(id, td->tableId);
  EXPECT_EQ(nullptr, getCatalog().getMetadataForTable("moved", false));
  sqlAndCompareResult("SELECT id FROM unrelated;", {{i(3)}});
}

TEST_P(SelfReferencingRenameTest, DropRenameAndRecreatePreservesSelfReference) {
  sql("ALTER TABLE emp DROP CONSTRAINT emp_mgr_fkey;");
  sql("ALTER TABLE emp RENAME TO staff;");
  sql("ALTER TABLE staff ADD CONSTRAINT emp_mgr_fkey "
      "FOREIGN KEY(manager) REFERENCES staff(id);");

  auto& catalog = getCatalog();
  EXPECT_EQ(nullptr, catalog.getMetadataForTable("emp", false));
  const auto td = catalog.getMetadataForTable("staff", false);
  ASSERT_NE(nullptr, td);
  auto tables = catalog.getPhysicalTablesDescriptors(td, false);
  if (GetParam()) {
    tables.push_back(td);
  }
  for (const auto table : tables) {
    const auto constraints = catalog.getTableConstraints(table);
    ASSERT_EQ(size_t(2), constraints.size());
    const auto& fk = constraints.back();
    EXPECT_EQ(Catalog_Namespace::TableConstraintType::ForeignKey, fk.type);
    EXPECT_EQ(std::optional<std::string>{"emp_mgr_fkey"}, fk.name);
    EXPECT_EQ((std::vector<std::string>{"manager"}), fk.column_names);
    ASSERT_TRUE(fk.foreign_key_reference);
    EXPECT_EQ("staff", fk.foreign_key_reference->table_name);
    EXPECT_EQ((std::vector<std::string>{"id"}), fk.foreign_key_reference->column_names);
    auto& sqlite = catalog.getSqliteConnector();
    sqlite.query("SELECT key_metainfo FROM mapd_table_key_metadata WHERE tableid=" +
                 std::to_string(table->tableId));
    ASSERT_EQ(size_t(1), sqlite.getNumRows());
    EXPECT_EQ(table->keyMetainfo, sqlite.getData<std::string>(0, 0));
  }
  EXPECT_EQ((std::vector<int32_t>{0}),
            catalog.getForeignKeyColumnOrdinals(td).at("emp_mgr_fkey"));
  sqlAndCompareResult("SELECT id, manager FROM staff ORDER BY id;",
                      {{i(1), i(1)}, {i(2), i(1)}});
  EXPECT_NO_THROW(sql("DROP TABLE staff;"));
}

INSTANTIATE_TEST_SUITE_P(NativeTables, SelfReferencingRenameTest, testing::Bool());

TEST_F(TableConstraintTest, DropConstraintReleasesDependencies) {
  sql("DROP TABLE IF EXISTS test_drop_constraint_child;");
  sql("DROP TABLE IF EXISTS test_drop_constraint_parent;");
  sql("CREATE TABLE test_drop_constraint_parent ("
      "id INTEGER NOT NULL, PRIMARY KEY (id));");
  sql("CREATE TABLE test_drop_constraint_child ("
      "parent_id INTEGER NOT NULL, FOREIGN KEY (parent_id) "
      "REFERENCES test_drop_constraint_parent (id));");

  auto& catalog = getCatalog();
  const auto parent_td =
      catalog.getMetadataForTable("test_drop_constraint_parent", false);
  const auto child_td = catalog.getMetadataForTable("test_drop_constraint_child", false);
  ASSERT_NE(parent_td, nullptr);
  ASSERT_NE(child_td, nullptr);
  const auto parent_constraints = catalog.getTableConstraints(parent_td);
  const auto child_constraints = catalog.getTableConstraints(child_td);
  ASSERT_EQ(parent_constraints.size(), size_t(1));
  ASSERT_EQ(child_constraints.size(), size_t(1));
  ASSERT_TRUE(parent_constraints.front().name);
  ASSERT_TRUE(child_constraints.front().name);
  EXPECT_FALSE(parent_constraints.front().name->empty());
  EXPECT_FALSE(child_constraints.front().name->empty());

  EXPECT_ANY_THROW(sql("ALTER TABLE test_drop_constraint_parent DROP CONSTRAINT " +
                       *parent_constraints.front().name + ";"));
  EXPECT_NO_THROW(sql("ALTER TABLE test_drop_constraint_child DROP CONSTRAINT " +
                      *child_constraints.front().name + ";"));
  EXPECT_NO_THROW(sql("ALTER TABLE test_drop_constraint_parent DROP CONSTRAINT " +
                      *parent_constraints.front().name + ";"));
  EXPECT_TRUE(catalog.getTableConstraints(parent_td).empty());
  EXPECT_TRUE(catalog.getTableConstraints(child_td).empty());

  EXPECT_NO_THROW(
      sql("ALTER TABLE test_drop_constraint_parent "
          "RENAME COLUMN id TO renamed_id;"));
  sql("DROP TABLE test_drop_constraint_child;");
  sql("DROP TABLE test_drop_constraint_parent;");
}

TEST_F(TableConstraintTest, InlineConstraintRejectsDuplicateColumnReference) {
  sql("DROP TABLE IF EXISTS test_duplicate_constraint_columns;");

  EXPECT_ANY_THROW(
      sql("CREATE TABLE test_duplicate_constraint_columns ("
          "id INTEGER, "
          "CONSTRAINT test_duplicate_constraint_columns_unique UNIQUE (id, id));"));
  EXPECT_EQ(nullptr,
            getCatalog().getMetadataForTable("test_duplicate_constraint_columns", false));
}

TEST_F(TableConstraintTest, InlineDuplicateConstraintsAreRejected) {
  sql("DROP TABLE IF EXISTS test_duplicate_constraints;");

  EXPECT_ANY_THROW(
      sql("CREATE TABLE test_duplicate_constraints ("
          "id INTEGER, "
          "CONSTRAINT test_duplicate_constraints_pk1 PRIMARY KEY (id), "
          "CONSTRAINT test_duplicate_constraints_pk2 PRIMARY KEY (id));"));
  EXPECT_EQ(nullptr,
            getCatalog().getMetadataForTable("test_duplicate_constraints", false));
}

TEST_P(CreateTableTest, BooleanAndNumberTypes) {
  std::string query =
      getCreateTableQuery(GetParam(),
                          "test_table",
                          "(bl BOOLEAN, bint BIGINT, bint8 BIGINT ENCODING FIXED(8), "
                          "bint16 BIGINT ENCODING FIXED(16), "
                          "bint32 BIGINT ENCODING FIXED(32), dc DECIMAL(5, 2), dc1 "
                          "DECIMAL(3), db DOUBLE, fl FLOAT, i INTEGER, "
                          "i8 INTEGER ENCODING FIXED(8), i16 INTEGER ENCODING FIXED(16), "
                          "si SMALLINT, si8 SMALLINT ENCODING FIXED(8), "
                          "ti TINYINT)");
  sql(query);

  auto& catalog = getCatalog();
  auto table = catalog.getMetadataForTable("test_table", false);
  assertTableDetails(table, GetParam(), "test_table", 15);

  auto columns = catalog.getAllColumnMetadataForTable(table->tableId, true, true, true);
  auto it = columns.begin();
  auto column = *it;
  ColumnAttributes expected_attributes{};
  expected_attributes.column_name = "bl";
  expected_attributes.size = 1;
  expected_attributes.type = kBOOLEAN;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "bint";
  expected_attributes.size = 8;
  expected_attributes.type = SQLTypes::kBIGINT;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "bint8";
  expected_attributes.size = 1;
  expected_attributes.type = kBIGINT;
  expected_attributes.encoding_type = kENCODING_FIXED;
  expected_attributes.encoding_size = 8;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "bint16";
  expected_attributes.size = 2;
  expected_attributes.type = kBIGINT;
  expected_attributes.encoding_type = kENCODING_FIXED;
  expected_attributes.encoding_size = 16;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "bint32";
  expected_attributes.size = 4;
  expected_attributes.type = kBIGINT;
  expected_attributes.encoding_type = kENCODING_FIXED;
  expected_attributes.encoding_size = 32;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "dc";
  expected_attributes.size = 4;
  expected_attributes.type = kDECIMAL;
  expected_attributes.encoding_type = kENCODING_FIXED;
  expected_attributes.encoding_size = 32;
  expected_attributes.precision = 5;
  expected_attributes.scale = 2;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "dc1";
  expected_attributes.size = 2;
  expected_attributes.type = kDECIMAL;
  expected_attributes.encoding_type = kENCODING_FIXED;
  expected_attributes.encoding_size = 16;
  expected_attributes.precision = 3;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "db";
  expected_attributes.size = 8;
  expected_attributes.type = kDOUBLE;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "fl";
  expected_attributes.size = 4;
  expected_attributes.type = kFLOAT;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "i";
  expected_attributes.size = 4;
  expected_attributes.type = kINT;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "i8";
  expected_attributes.size = 1;
  expected_attributes.type = kINT;
  expected_attributes.encoding_type = kENCODING_FIXED;
  expected_attributes.encoding_size = 8;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "i16";
  expected_attributes.size = 2;
  expected_attributes.type = kINT;
  expected_attributes.encoding_type = kENCODING_FIXED;
  expected_attributes.encoding_size = 16;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "si";
  expected_attributes.size = 2;
  expected_attributes.type = kSMALLINT;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "si8";
  expected_attributes.size = 1;
  expected_attributes.type = kSMALLINT;
  expected_attributes.encoding_type = kENCODING_FIXED;
  expected_attributes.encoding_size = 8;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "ti";
  expected_attributes.size = 1;
  expected_attributes.type = kTINYINT;
  assertColumnDetails(expected_attributes, column);
}

TEST_P(CreateTableTest, DateAndTimestampTypes) {
  std::string query = getCreateTableQuery(
      GetParam(),
      "test_table",
      "(dt DATE, dt16 DATE ENCODING FIXED(16), dt16_days DATE ENCODING DAYS(16), t TIME, "
      "t32 TIME ENCODING FIXED(32), tp0 TIMESTAMP(0), tp3 TIMESTAMP(3), tp6 "
      "TIMESTAMP(6), "
      "tp9 TIMESTAMP(9), tp32 TIMESTAMP ENCODING FIXED(32))");
  sql(query);

  auto& catalog = getCatalog();
  auto table = catalog.getMetadataForTable("test_table", false);
  assertTableDetails(table, GetParam(), "test_table", 10);

  auto columns = catalog.getAllColumnMetadataForTable(table->tableId, true, true, true);
  auto it = columns.begin();
  auto column = *it;
  ColumnAttributes expected_attributes{};
  expected_attributes.column_name = "dt";
  expected_attributes.size = 4;
  expected_attributes.type = kDATE;
  expected_attributes.encoding_type = kENCODING_DATE_IN_DAYS;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "dt16";
  expected_attributes.size = 2;
  expected_attributes.type = kDATE;
  expected_attributes.encoding_type = kENCODING_DATE_IN_DAYS;
  expected_attributes.encoding_size = 16;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "dt16_days";
  expected_attributes.size = 2;
  expected_attributes.type = kDATE;
  expected_attributes.encoding_type = kENCODING_DATE_IN_DAYS;
  expected_attributes.encoding_size = 16;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "t";
  expected_attributes.size = 8;
  expected_attributes.type = kTIME;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "t32";
  expected_attributes.size = 4;
  expected_attributes.type = kTIME;
  expected_attributes.encoding_type = kENCODING_FIXED;
  expected_attributes.encoding_size = 32;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "tp0";
  expected_attributes.size = 8;
  expected_attributes.type = kTIMESTAMP;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "tp3";
  expected_attributes.size = 8;
  expected_attributes.type = kTIMESTAMP;
  expected_attributes.precision = 3;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "tp6";
  expected_attributes.size = 8;
  expected_attributes.type = kTIMESTAMP;
  expected_attributes.precision = 6;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "tp9";
  expected_attributes.size = 8;
  expected_attributes.type = kTIMESTAMP;
  expected_attributes.precision = 9;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "tp32";
  expected_attributes.size = 4;
  expected_attributes.type = kTIMESTAMP;
  expected_attributes.encoding_type = kENCODING_FIXED;
  expected_attributes.encoding_size = 32;
  assertColumnDetails(expected_attributes, column);
}

TEST_P(CreateTableTest, TextTypes) {
  std::string query = getCreateTableQuery(
      GetParam(),
      "test_table",
      "(t TEXT ENCODING DICT, t8 TEXT ENCODING DICT(8), t16 TEXT ENCODING DICT(16), "
      "t32 TEXT ENCODING DICT(32), t_non_encoded TEXT ENCODING NONE)");
  sql(query);

  auto& catalog = getCatalog();
  auto table = catalog.getMetadataForTable("test_table", false);
  assertTableDetails(table, GetParam(), "test_table", 5);

  auto columns = catalog.getAllColumnMetadataForTable(table->tableId, true, true, true);
  auto it = columns.begin();
  auto column = *it;
  ColumnAttributes expected_attributes{};
  expected_attributes.column_name = "t";
  expected_attributes.size = 4;
  expected_attributes.type = kTEXT;
  expected_attributes.encoding_type = kENCODING_DICT;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "t8";
  expected_attributes.size = 1;
  expected_attributes.type = kTEXT;
  expected_attributes.encoding_type = kENCODING_DICT;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "t16";
  expected_attributes.size = 2;
  expected_attributes.type = kTEXT;
  expected_attributes.encoding_type = kENCODING_DICT;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "t32";
  expected_attributes.size = 4;
  expected_attributes.type = kTEXT;
  expected_attributes.encoding_type = kENCODING_DICT;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "t_non_encoded";
  expected_attributes.type = kTEXT;
  assertColumnDetails(expected_attributes, column);
}

TEST_P(CreateTableTest, GeoTypes) {
  std::string query = getCreateTableQuery(
      GetParam(),
      "test_table",
      "(ls LINESTRING, mpoly MULTIPOLYGON, p POINT, poly POLYGON, p1 GEOMETRY(POINT), "
      "p2 GEOMETRY(POINT, 4326), p3 GEOMETRY(POINT, 4326) ENCODING NONE, p4 "
      "GEOMETRY(POINT, 900913), "
      "ls1 GEOMETRY(LINESTRING, 4326) ENCODING COMPRESSED(32), ls2 GEOMETRY(LINESTRING, "
      "4326) ENCODING NONE, "
      "poly1 GEOMETRY(POLYGON, 4326) ENCODING COMPRESSED(32), mpoly1 "
      "GEOMETRY(MULTIPOLYGON, 4326))");
  sql(query);

  auto& catalog = getCatalog();
  auto table = catalog.getMetadataForTable("test_table", false);
  /**
   * LINESTRING adds 2 additional columns, MULTIPOLYGON adds 4 additional columns,
   * POINT adds 1 additional column, and POLYGON adds 3 additional columns when
   * expanded.
   */
  assertTableDetails(table, GetParam(), "test_table", 37);

  auto columns = catalog.getAllColumnMetadataForTable(table->tableId, true, true, true);
  auto it = columns.begin();
  auto column = *it;
  ColumnAttributes expected_attributes{};
  expected_attributes.column_name = "ls";
  expected_attributes.type = kLINESTRING;
  expected_attributes.sub_type = kGEOMETRY;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 3);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "mpoly";
  expected_attributes.type = kMULTIPOLYGON;
  expected_attributes.sub_type = kGEOMETRY;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 5);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "p";
  expected_attributes.type = kPOINT;
  expected_attributes.sub_type = kGEOMETRY;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 2);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "poly";
  expected_attributes.type = kPOLYGON;
  expected_attributes.sub_type = kGEOMETRY;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 4);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "p1";
  expected_attributes.type = kPOINT;
  expected_attributes.sub_type = kGEOMETRY;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 2);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "p2";
  expected_attributes.type = kPOINT;
  expected_attributes.sub_type = kGEOMETRY;
  expected_attributes.precision = 4326;
  expected_attributes.scale = 4326;
  expected_attributes.encoding_type = kENCODING_GEOINT;
  expected_attributes.encoding_size = 32;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 2);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "p3";
  expected_attributes.type = kPOINT;
  expected_attributes.sub_type = kGEOMETRY;
  expected_attributes.precision = 4326;
  expected_attributes.scale = 4326;
  expected_attributes.encoding_type = kENCODING_NONE;
  expected_attributes.encoding_size = 0;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 2);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "p4";
  expected_attributes.type = kPOINT;
  expected_attributes.sub_type = kGEOMETRY;
  expected_attributes.precision = 900913;
  expected_attributes.scale = 900913;
  expected_attributes.encoding_type = kENCODING_NONE;
  expected_attributes.encoding_size = 0;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 2);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "ls1";
  expected_attributes.type = kLINESTRING;
  expected_attributes.sub_type = kGEOMETRY;
  expected_attributes.precision = 4326;
  expected_attributes.scale = 4326;
  expected_attributes.encoding_type = kENCODING_GEOINT;
  expected_attributes.encoding_size = 32;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 3);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "ls2";
  expected_attributes.type = kLINESTRING;
  expected_attributes.sub_type = kGEOMETRY;
  expected_attributes.precision = 4326;
  expected_attributes.scale = 4326;
  expected_attributes.encoding_type = kENCODING_NONE;
  expected_attributes.encoding_size = 0;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 3);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "poly1";
  expected_attributes.type = kPOLYGON;
  expected_attributes.sub_type = kGEOMETRY;
  expected_attributes.precision = 4326;
  expected_attributes.scale = 4326;
  expected_attributes.encoding_type = kENCODING_GEOINT;
  expected_attributes.encoding_size = 32;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 4);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "mpoly1";
  expected_attributes.type = kMULTIPOLYGON;
  expected_attributes.sub_type = kGEOMETRY;
  expected_attributes.precision = 4326;
  expected_attributes.scale = 4326;
  expected_attributes.encoding_type = kENCODING_GEOINT;
  expected_attributes.encoding_size = 32;
  assertColumnDetails(expected_attributes, column);
}

TEST_P(CreateTableTest, ArrayTypes) {
  std::string query = getCreateTableQuery(
      GetParam(),
      "test_table",
      R"((t TINYINT[], t2 TINYINT[1], i INTEGER[], i2 INTEGER[1], bint BIGINT[], bint2 BIGINT[1],
      txt TEXT[] ENCODING DICT(32), txt2 TEXT[1] ENCODING DICT(32), f FLOAT[], f2 FLOAT[1], d DOUBLE[], d2 DOUBLE[1], dc DECIMAL(18,6)[], dc2 DECIMAL(18,6)[1], b BOOLEAN[], b2 BOOLEAN[1], dt DATE[], dt2 DATE[1], tm TIME[], tm2 TIME[1], tp TIMESTAMP[], tp2 TIMESTAMP[1], tp3 TIMESTAMP(3)[], tp4 TIMESTAMP(9)[1]))");
  sql(query);

  auto& catalog = getCatalog();
  auto table = catalog.getMetadataForTable("test_table", false);
  assertTableDetails(table, GetParam(), "test_table", 24);

  auto columns = catalog.getAllColumnMetadataForTable(table->tableId, true, true, true);
  auto it = columns.begin();
  auto column = *it;
  ColumnAttributes expected_attributes{};
  expected_attributes.column_name = "t";
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kTINYINT;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "t2";
  expected_attributes.size = 1;
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kTINYINT;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "i";
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kINT;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "i2";
  expected_attributes.size = 4;
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kINT;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "bint";
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kBIGINT;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "bint2";
  expected_attributes.size = 8;
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kBIGINT;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "txt";
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kTEXT;
  expected_attributes.encoding_type = kENCODING_DICT;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "txt2";
  expected_attributes.size = 4;
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kTEXT;
  expected_attributes.encoding_type = kENCODING_DICT;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "f";
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kFLOAT;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "f2";
  expected_attributes.size = 4;
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kFLOAT;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "d";
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kDOUBLE;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "d2";
  expected_attributes.size = 8;
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kDOUBLE;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "dc";
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kDECIMAL;
  expected_attributes.precision = 18;
  expected_attributes.scale = 6;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "dc2";
  expected_attributes.size = 8;
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kDECIMAL;
  expected_attributes.precision = 18;
  expected_attributes.scale = 6;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "b";
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kBOOLEAN;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "b2";
  expected_attributes.size = 1;
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kBOOLEAN;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "dt";
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kDATE;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "dt2";
  expected_attributes.size = 8;
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kDATE;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "tm";
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kTIME;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "tm2";
  expected_attributes.size = 8;
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kTIME;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "tp";
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kTIMESTAMP;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "tp2";
  expected_attributes.size = 8;
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kTIMESTAMP;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "tp3";
  expected_attributes.size = -1;
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kTIMESTAMP;
  expected_attributes.precision = 3;
  assertColumnDetails(expected_attributes, column);

  std::advance(it, 1);
  column = *it;
  expected_attributes = {};
  expected_attributes.column_name = "tp4";
  expected_attributes.size = 8;
  expected_attributes.type = kARRAY;
  expected_attributes.sub_type = kTIMESTAMP;
  expected_attributes.precision = 9;
  assertColumnDetails(expected_attributes, column);
}

TEST_P(CreateTableTest, FixedEncodingForNonNumberOrTimeType) {
  std::string query =
      getCreateTableQuery(GetParam(), "test_table", "(col1 POINT ENCODING FIXED(8))");
  EXPECT_ANY_THROW(sql(query));
}

TEST_P(CreateTableTest, DictEncodingNonTextType) {
  std::string query =
      getCreateTableQuery(GetParam(), "test_table", "(col1 INTEGER ENCODING DICT)");
  queryAndAssertException(query,
                          "col1: Dictionary encoding is only supported on "
                          "string or string array columns.");
}

TEST_P(CreateTableTest, CompressedEncodingNonWGS84GeoType) {
  std::string query = getCreateTableQuery(
      GetParam(), "test_table", "(col1 GEOMETRY(POINT, 900913) ENCODING COMPRESSED(32))");
  queryAndAssertException(
      query, "col1: COMPRESSED encoding is only supported on WGS84 geo columns.");
}

TEST_P(CreateTableTest, CompressedEncodingNon32Bit) {
  std::string query = getCreateTableQuery(
      GetParam(), "test_table", "(col1 GEOMETRY(POINT, 4326) ENCODING COMPRESSED(16))");
  queryAndAssertException(query,
                          "col1: only 32-bit COMPRESSED geo encoding is supported");
}

TEST_P(CreateTableTest, DaysEncodingNonDateType) {  // Param for DECIMAL and NUMERIC
  std::string query =
      getCreateTableQuery(GetParam(), "test_table", "(col1 TIME ENCODING DAYS(16))");
  queryAndAssertException(query,
                          "col1: Days encoding is only supported for DATE columns.");
}

TEST_P(CreateTableTest, NonEncodedDictArray) {
  std::string query =
      getCreateTableQuery(GetParam(), "test_table", "(col1 TEXT[] ENCODING NONE)");
  queryAndAssertException(query,
                          "col1: Array of strings must be dictionary encoded. "
                          "Specify ENCODING DICT");
}

TEST_P(CreateTableTest, FixedLengthArrayOfVarLengthType) {
  std::string query =
      getCreateTableQuery(GetParam(), "test_table", "(col1 LINESTRING[5])");
  EXPECT_ANY_THROW(sql(query));
}

TEST_P(CreateTableTest, UnsupportedTimestampPrecision) {
  std::string query =
      getCreateTableQuery(GetParam(), "test_table", "(col1 TIMESTAMP(10))");
  queryAndAssertException(query,
                          "Only TIMESTAMP(n) where n = (0,3,6,9) are supported now.");
}

TEST_P(CreateTableTest, UnsupportedTimePrecision) {
  std::string query = getCreateTableQuery(GetParam(), "test_table", "(col1 TIME(1))");
  queryAndAssertException(query, "Only TIME(0) is supported now.");
}

TEST_P(CreateTableTest, NotNullColumnConstraint) {
  sql(getCreateTableQuery(GetParam(), "test_table", "(col1 INTEGER NOT NULL)"));

  auto& catalog = getCatalog();
  auto table = catalog.getMetadataForTable("test_table", false);
  auto column = catalog.getMetadataForColumn(table->tableId, "col1");

  ASSERT_TRUE(column->columnType.get_notnull());
}

TEST_P(CreateTableTest, DuplicateColumnNames) {
  std::string query =
      getCreateTableQuery(GetParam(), "test_table", "(col1 INTEGER, col1 INTEGER)");
  queryAndAssertException(query, "Column 'col1' defined more than once");
}

TEST_P(CreateTableTest, ExistingTableWithIfNotExists) {
  sql(getCreateTableQuery(GetParam(), "test_table", "(col1 INTEGER)"));
  sql(getCreateTableQuery(GetParam(), "test_table", "(col1 INTEGER)", true));

  auto& catalog = getCatalog();
  auto table = catalog.getMetadataForTable("test_table", false);
  assertTableDetails(table, GetParam(), "test_table", 1);

  auto column = catalog.getMetadataForColumn(table->tableId, "col1");
  ColumnAttributes expected_attributes{};
  expected_attributes.column_name = "col1";
  expected_attributes.size = 4;
  expected_attributes.type = kINT;
  assertColumnDetails(expected_attributes, column);
}

TEST_P(CreateTableTest, ExistingTableWithoutIfNotExists) {
  std::string query = getCreateTableQuery(GetParam(), "test_table", "(col1 INTEGER)");
  sql(query);
  queryAndAssertException(query,
                          "Table or View with name \"test_table\" already exists.");
}

TEST_P(CreateTableTest, UnauthorizedUser) {
  createTestUser();
  login("test_user", "test_pass");
  std::string query = getCreateTableQuery(GetParam(), "test_table", "(col1 INTEGER)");

  if (GetParam() == ddl_utils::TableType::FOREIGN_TABLE) {
    queryAndAssertException(query,
                            "Foreign table \"test_table\" will not be "
                            "created. User has no CREATE TABLE privileges.");
  } else {
    queryAndAssertException(query,
                            "Table test_table will not be created. User has "
                            "no create privileges.");
  }
}

TEST_P(CreateTableTest, AuthorizedUser) {
  auto user_id = createTestUser();
  sql("GRANT CREATE TABLE ON DATABASE " + shared::kDefaultDbName + " TO test_user;");
  login("test_user", "test_pass");

  sql(getCreateTableQuery(GetParam(), "test_table", "(col1 INTEGER)"));

  auto& catalog = getCatalog();
  auto table = catalog.getMetadataForTable("test_table", false);
  assertTableDetails(table, GetParam(), "test_table", 1, user_id);

  auto column = catalog.getMetadataForColumn(table->tableId, "col1");
  ColumnAttributes expected_attributes{};
  expected_attributes.column_name = "col1";
  expected_attributes.size = 4;
  expected_attributes.type = kINT;
  assertColumnDetails(expected_attributes, column);
}

TEST_P(CreateTableTest, WithFragmentSizeOption) {
  sql(getCreateTableQuery(
      GetParam(), "test_table", "(col1 INTEGER)", {{"fragment_size", "10"}}));

  auto& catalog = getCatalog();
  auto table = catalog.getMetadataForTable("test_table", false);
  assertTableDetails(table, GetParam(), "test_table", 1, 0, 10);

  auto column = catalog.getMetadataForColumn(table->tableId, "col1");
  ColumnAttributes expected_attributes{};
  expected_attributes.column_name = "col1";
  expected_attributes.size = 4;
  expected_attributes.type = kINT;
  assertColumnDetails(expected_attributes, column);
}

TEST_P(CreateTableTest, MaxFragmentSizeExceeded) {
  auto query = (getCreateTableQuery(
      GetParam(), "test_table", "(col1 INTEGER)", {{"fragment_size", "3147483646"}}));
  queryAndAssertException(
      query,
      "Invalid value \"3147483646\" provided for FRAGMENT_SIZE "
      "option, expected a positive integer between 1 and 2147483647.");
}

TEST_P(CreateTableTest, OverflowFragmentSize) {
  auto query = (getCreateTableQuery(GetParam(),
                                    "test_table",
                                    "(col1 INTEGER)",
                                    {{"fragment_size", "9223372036854775808"}}));
  if (GetParam() == ddl_utils::TableType::FOREIGN_TABLE) {
    queryAndAssertException(
        query,
        "Invalid value \"9223372036854775808\" provided for FRAGMENT_SIZE "
        "option, expected a positive integer between 1 and 2147483647.");
  } else {
    queryAndAssertException(query, "Unable to handle literal for fragment_size");
  }
}

TEST_P(CreateTableTest, ZeroFragmentSize) {
  auto query = (getCreateTableQuery(
      GetParam(), "test_table", "(col1 INTEGER)", {{"fragment_size", "0"}}));
  queryAndAssertException(query,
                          "Invalid value \"0\" provided for FRAGMENT_SIZE option, "
                          "expected a positive integer between 1 and 2147483647.");
}

TEST_P(CreateTableTest, NegativeFragmentSize) {
  auto query = (getCreateTableQuery(
      GetParam(), "test_table", "(col1 INTEGER)", {{"fragment_size", "-1"}}));
  queryAndAssertException(query,
                          "Invalid value \"-1\" provided for FRAGMENT_SIZE option, "
                          "expected a positive integer between 1 and 2147483647.");
}

TEST_P(CreateTableTest, UnsupportedGeometrySyntax) {
  auto query = getCreateTableQuery(GetParam(), "test_table", "(geom GEOMETRY)");
  queryAndAssertException(query, "Unsupported type \"GEOMETRY\" specified.");
}

TEST_P(CreateTableTest, UnsupportedGeographySyntax) {
  auto query = getCreateTableQuery(GetParam(), "test_table", "(geom GEOGRAPHY)");
  queryAndAssertPartialException(query, "Incorrect syntax near the keyword 'GEOGRAPHY'");
}

INSTANTIATE_TEST_SUITE_P(CreateAndDropTableDdlTest,
                         CreateTableTest,
                         testing::Values(ddl_utils::TableType::TABLE,
                                         ddl_utils::TableType::FOREIGN_TABLE),
                         [](const auto& param_info) {
                           return ddl_utils::table_type_enum_to_string(param_info.param);
                         });

class NegativePrecisionOrDimensionTest
    : public CreateAndDropTableDdlTest,
      public testing::WithParamInterface<std::tuple<ddl_utils::TableType, std::string>> {
};

TEST_P(NegativePrecisionOrDimensionTest, NegativePrecisionOrDimension) {
  const auto& [table_type, data_type] = GetParam();
  try {
    sql(getCreateTableQuery(table_type, "test_table", "(col1 " + data_type + "(-1))"));
    FAIL() << "An exception should have been thrown for this test case.";
  } catch (const TDBException& e) {
    if (table_type == ddl_utils::TableType::FOREIGN_TABLE) {
      ASSERT_TRUE(e.error_msg.find("SQL Error") != std::string::npos);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    CreateTableTest,
    NegativePrecisionOrDimensionTest,
    testing::Combine(testing::Values(ddl_utils::TableType::TABLE,
                                     ddl_utils::TableType::FOREIGN_TABLE),
                     testing::Values("CHAR", "VARCHAR", "DECIMAL", "NUMERIC")),
    [](const auto& param_info) {
      return ddl_utils::table_type_enum_to_string(std::get<0>(param_info.param)) + "_" +
             std::get<1>(param_info.param);
    });

class PrecisionAndScaleTest
    : public CreateAndDropTableDdlTest,
      public testing::WithParamInterface<std::tuple<ddl_utils::TableType, std::string>> {
};

TEST_P(PrecisionAndScaleTest, MaxPrecisionExceeded) {
  const auto& [table_type, data_type] = GetParam();
  std::string query =
      getCreateTableQuery(table_type, "test_table", "(col1 " + data_type + "(20))");
  queryAndAssertException(query,
                          "DECIMAL and NUMERIC precision cannot be larger than 18.");
}

TEST_P(PrecisionAndScaleTest, ScaleNotLessThanPrecision) {
  const auto& [table_type, data_type] = GetParam();
  std::string query =
      getCreateTableQuery(table_type, "test_table", "(col1 " + data_type + "(10, 10))");
  queryAndAssertException(query,
                          "DECIMAL and NUMERIC must have precision larger than scale.");
}

INSTANTIATE_TEST_SUITE_P(
    CreateTableTest,
    PrecisionAndScaleTest,
    testing::Combine(testing::Values(ddl_utils::TableType::TABLE,
                                     ddl_utils::TableType::FOREIGN_TABLE),
                     testing::Values("DECIMAL", "NUMERIC")),
    [](const auto& param_info) {
      return ddl_utils::table_type_enum_to_string(std::get<0>(param_info.param)) + "_" +
             std::get<1>(param_info.param);
    });

class CreateForeignTableTest : public CreateAndDropTableDdlTest {
 protected:
  void SetUp() override {
    CreateAndDropTableDdlTest::SetUp();
    sql("DROP FOREIGN TABLE IF EXISTS test_foreign_table;");
    dropTestUser();
  }

  void TearDown() override {
    g_enable_fsi = true;
    g_enable_s3_fsi = false;
    loginAdmin();
    sql("DROP FOREIGN TABLE IF EXISTS test_foreign_table;");
    sql("DROP SERVER IF EXISTS test_server;");
    sql("DROP SERVER IF EXISTS test_server_ce;");
    dropTestUser();
    CreateAndDropTableDdlTest::TearDown();
  }

  void assertOptionEquals(const foreign_storage::ForeignTable* table,
                          const std::string& key,
                          const std::string& value) {
    if (const auto& opt_it = table->options.find(key); opt_it != table->options.end()) {
      ASSERT_EQ(opt_it->second, value);
    } else {
      FAIL() << "Expected value for option " << key;
    }
  }

  const foreign_storage::ForeignTable* getForeignTable(
      const std::string& filename) const {
    auto table = getCatalog().getMetadataForTable(filename, false);
    CHECK(table);
    auto foreign_table = dynamic_cast<const foreign_storage::ForeignTable*>(table);
    return foreign_table;
  }

  std::unique_ptr<const foreign_storage::ForeignTable> getForeignTableFromStorage(
      const std::string& filename) const {
    return getCatalog().getForeignTableFromStorage(getForeignTable(filename)->tableId);
  }

  // Asserts option is as expected for in-memory table then again in catalog storage.
  void assertOptionEquals(const std::string& key, const std::string& value) {
    assertOptionEquals(getForeignTable("test_foreign_table"), key, value);
    assertOptionEquals(
        getForeignTableFromStorage("test_foreign_table").get(), key, value);
  }
};

TEST_F(CreateForeignTableTest, NonExistentServer) {
  std::string query{
      "CREATE FOREIGN TABLE test_foreign_table(col1 INTEGER) SERVER "
      "non_existent_server;"};
  queryAndAssertException(
      query,
      "Foreign Table with name \"test_foreign_table\" can not be created. "
      "Associated foreign server with name \"non_existent_server\" does not exist.");
}

TEST_F(CreateForeignTableTest, DefaultCsvFileServerName) {
  sql("CREATE FOREIGN TABLE test_foreign_table(col1 INTEGER) "
      "SERVER default_local_delimited WITH (file_path = '" +
      getTestFilePath() + "');");
  ASSERT_NE(nullptr, getCatalog().getMetadataForTable("test_foreign_table", false));
}

TEST_F(CreateForeignTableTest, DefaultParquetFileServerName) {
  sql("CREATE FOREIGN TABLE test_foreign_table(col1 INTEGER) "
      "SERVER default_local_parquet WITH (file_path = '" +
      getTestFilePath() + "');");
  ASSERT_NE(nullptr, getCatalog().getMetadataForTable("test_foreign_table", false));
}

TEST_F(CreateForeignTableTest, InvalidTableOption) {
  std::string query{
      "CREATE FOREIGN TABLE test_foreign_table(col1 INTEGER) "
      "SERVER default_local_delimited WITH (invalid_option = 'value');"};
  queryAndAssertException(query, "Invalid foreign table option \"INVALID_OPTION\".");
}

TEST_F(CreateForeignTableTest, WrongTableOptionCharacterSize) {
  std::string query{
      "CREATE FOREIGN TABLE test_foreign_table(col1 INTEGER) "
      "SERVER default_local_delimited WITH (delimiter = ',,', file_path = '" +
      getTestFilePath() + "');"};
  queryAndAssertException(query,
                          "Invalid value specified for option \"DELIMITER\". "
                          "Expected a single character, \"\\n\" or  \"\\t\".");
}

TEST_F(CreateForeignTableTest, InvalidTableOptionBooleanValue) {
  std::string query{
      "CREATE FOREIGN TABLE test_foreign_table(col1 INTEGER) "
      "SERVER default_local_delimited WITH (header = 'value', file_path = '" +
      getTestFilePath() + "');"};
  queryAndAssertException(
      query,
      "Invalid boolean value specified for \"HEADER\" foreign table option. "
      "Value must be either 'true' or 'false'.");
}

TEST_F(CreateForeignTableTest, FsiDisabled) {
  g_enable_fsi = false;
  std::string query = getCreateTableQuery(
      ddl_utils::TableType::FOREIGN_TABLE, "test_foreign_table", "(col1 INTEGER)");
  // Exception differs depending on which parser is enabled
  EXPECT_ANY_THROW(sql(query));
}

TEST_F(CreateForeignTableTest, DefaultServerWrapperPathMissingCsv) {
  queryAndAssertException(
      "CREATE FOREIGN TABLE test_foreign_table(col1 INTEGER) "
      "SERVER default_local_delimited;",
      "No file_path found for Foreign Table \"test_foreign_table\". "
      "Table must have either set a \"FILE_PATH\" "
      "option, or its parent server must have set a \"BASE_PATH\" option.");
}

TEST_F(CreateForeignTableTest, DefaultServerWrapperPathMissingParquet) {
  queryAndAssertException(
      "CREATE FOREIGN TABLE test_foreign_table(col1 INTEGER) "
      "SERVER default_local_parquet;",
      "No file_path found for Foreign Table \"test_foreign_table\". "
      "Table must have either set a \"FILE_PATH\" "
      "option, or its parent server must have set a \"BASE_PATH\" option.");
}

TEST_F(CreateForeignTableTest, ServerPathPresentWrapperPathMissing) {
  sql("CREATE SERVER test_server FOREIGN DATA WRAPPER delimited_file WITH (storage_type "
      "= "
      "'LOCAL_FILE', base_path = '" +
      bf::canonical("../../Tests/FsiDataFiles/example_1_dir").string() + "');");
  sql("CREATE FOREIGN TABLE test_foreign_table(t TEXT, i INTEGER[]) "
      "SERVER test_server;");
  sql("SELECT * FROM test_foreign_table;");
}

TEST_F(CreateForeignTableTest, ServerPathPresentWrapperPathEmpty) {
  sql("CREATE SERVER test_server FOREIGN DATA WRAPPER delimited_file WITH (storage_type "
      "= "
      "'LOCAL_FILE', base_path = '" +
      bf::canonical("../../Tests/FsiDataFiles/example_1_dir").string() + "');");
  sql("CREATE FOREIGN TABLE test_foreign_table(t TEXT, i INTEGER[]) "
      "SERVER test_server WITH (file_path = '');");
  sql("SELECT * FROM test_foreign_table;");
}

TEST_F(CreateForeignTableTest, ServerPathMissingWrapperPathMissing) {
  sql("CREATE SERVER test_server FOREIGN DATA WRAPPER delimited_file WITH (storage_type "
      "= "
      "'LOCAL_FILE');");
  queryAndAssertException(
      "CREATE FOREIGN TABLE test_foreign_table(t TEXT, i INTEGER[]) "
      "SERVER test_server;",
      "No file_path found for Foreign Table \"test_foreign_table\". "
      "Table must have either set a \"FILE_PATH\" "
      "option, or its parent server must have set a \"BASE_PATH\" option.");
}

TEST_F(CreateForeignTableTest, UnsupportedOption) {
  queryAndAssertException(
      "CREATE FOREIGN TABLE test_foreign_table(col1 INTEGER) "
      "SERVER default_local_delimited WITH (file_path = '" +
          getTestFilePath() + "', shard_count = 4);",
      "Invalid foreign table option \"SHARD_COUNT\".");
}

TEST_F(CreateForeignTableTest, ServerPathMissingWrapperPathRelative) {
  sql("CREATE FOREIGN TABLE test_foreign_table(col1 INTEGER) "
      "SERVER default_local_delimited WITH (file_path = "
      "'../../Tests/FsiDataFiles/0.csv');");
  sql("SELECT * FROM test_foreign_table;");
}

TEST_F(CreateForeignTableTest, S3SelectWrongServer) {
  std::string query =
      "CREATE FOREIGN TABLE test_foreign_table (t TEXT) "s +
      "SERVER default_local_delimited WITH (S3_ACCESS_TYPE = 'S3_SELECT', "
      "file_path = '../../Tests/FsiDataFiles/0.csv');";
  queryAndAssertException(
      query,
      "The \"S3_ACCESS_TYPE\" option is only valid for foreign tables using "
      "servers with \"STORAGE_TYPE\" option value of \"AWS_S3\".");
}

TEST_F(CreateForeignTableTest, UnauthorizedServerUsage) {
  sql("CREATE SERVER test_server FOREIGN DATA WRAPPER delimited_file "
      "WITH (storage_type = 'LOCAL_FILE', base_path = '');");
  createTestUser();
  sql("GRANT CREATE TABLE ON DATABASE " + shared::kDefaultDbName + " TO test_user;");
  login("test_user", "test_pass");
  queryAndAssertException(
      "CREATE FOREIGN TABLE test_foreign_table(t TEXT, i INTEGER[]) "
      "SERVER test_server WITH (file_path = '../../Tests/FsiDataFiles/0.csv');",
      "Current user does not have USAGE privilege on foreign server: "
      "test_server");
}

TEST_F(CreateForeignTableTest, AuthorizedServerUsage) {
  sql("CREATE SERVER test_server FOREIGN DATA WRAPPER delimited_file "
      "WITH (storage_type = 'LOCAL_FILE', base_path = '');");
  createTestUser();
  sql("GRANT CREATE TABLE ON DATABASE " + shared::kDefaultDbName + " TO test_user;");
  sql("GRANT USAGE ON SERVER test_server TO test_user;");
  login("test_user", "test_pass");
  sql("CREATE FOREIGN TABLE test_foreign_table(t TEXT, i INTEGER[]) "
      "SERVER test_server WITH (file_path = '" +
      getTestFilePath() + "');");
  sql("SELECT * FROM test_foreign_table;");
}

TEST_F(CreateForeignTableTest, AuthorizedDatabaseServerUser) {
  sql("CREATE SERVER test_server FOREIGN DATA WRAPPER delimited_file "
      "WITH (storage_type = 'LOCAL_FILE', base_path = '');");
  createTestUser();
  sql("GRANT CREATE TABLE ON DATABASE " + shared::kDefaultDbName + " TO test_user;");
  sql("GRANT SERVER USAGE ON DATABASE " + shared::kDefaultDbName + " TO test_user;");
  login("test_user", "test_pass");
  sql("CREATE FOREIGN TABLE test_foreign_table(t TEXT, i INTEGER[]) "
      "SERVER test_server WITH (file_path = '" +
      getTestFilePath() + "');");
  sql("SELECT * FROM test_foreign_table;");
}

TEST_F(CreateForeignTableTest, NonSuserServerOwnerUsage) {
  createTestUser();
  sql("GRANT CREATE TABLE ON DATABASE " + shared::kDefaultDbName + " TO test_user;");
  sql("GRANT CREATE SERVER ON DATABASE " + shared::kDefaultDbName + " TO test_user;");
  login("test_user", "test_pass");
  sql("CREATE SERVER test_server FOREIGN DATA WRAPPER delimited_file "
      "WITH (storage_type = 'LOCAL_FILE', base_path = '');");
  sql("CREATE FOREIGN TABLE test_foreign_table(t TEXT, i INTEGER[]) "
      "SERVER test_server WITH (file_path = '" +
      getTestFilePath() + "');");
  sql("SELECT * FROM test_foreign_table;");
}

TEST_F(CreateForeignTableTest, RevokedServerUsage) {
  sql("CREATE SERVER test_server FOREIGN DATA WRAPPER delimited_file "
      "WITH (storage_type = 'LOCAL_FILE', base_path = '');");
  createTestUser();
  sql("GRANT CREATE TABLE ON DATABASE " + shared::kDefaultDbName + " TO test_user;");
  sql("GRANT USAGE ON SERVER test_server TO test_user;");
  sql("REVOKE USAGE ON SERVER test_server FROM test_user;");
  login("test_user", "test_pass");
  queryAndAssertException(
      "CREATE FOREIGN TABLE test_foreign_table(t TEXT, i INTEGER[]) "
      "SERVER test_server WITH (file_path = '../../Tests/FsiDataFiles/0.csv');",
      "Current user does not have USAGE privilege on foreign server: "
      "test_server");
}

TEST_F(CreateForeignTableTest, RevokedDatabaseServerUsage) {
  sql("CREATE SERVER test_server FOREIGN DATA WRAPPER delimited_file "
      "WITH (storage_type = 'LOCAL_FILE', base_path = '');");
  createTestUser();
  sql("GRANT CREATE TABLE ON DATABASE " + shared::kDefaultDbName + " TO test_user;");
  sql("GRANT SERVER USAGE ON DATABASE " + shared::kDefaultDbName + " TO test_user;");
  sql("REVOKE SERVER USAGE ON DATABASE " + shared::kDefaultDbName + " FROM test_user;");
  login("test_user", "test_pass");
  queryAndAssertException(
      "CREATE FOREIGN TABLE test_foreign_table(t TEXT, i INTEGER[]) "
      "SERVER test_server WITH (file_path = '../../Tests/FsiDataFiles/0.csv');",
      "Current user does not have USAGE privilege on foreign server: "
      "test_server");
}

TEST_F(CreateForeignTableTest, TableDirectoryIsNotCreated) {
  sql(getCreateTableQuery(ddl_utils::TableType::FOREIGN_TABLE,
                          "test_foreign_table",
                          "(t TEXT, i INTEGER[])"));
  sql("SELECT * FROM test_foreign_table;");
  ASSERT_FALSE(boost::filesystem::exists(getTableDirPath()));
}

TEST_F(CreateForeignTableTest, RegexParserWrapperWithMissingLineRegex) {
  std::string query = "CREATE FOREIGN TABLE test_foreign_table (t TEXT) "s +
                      "SERVER default_local_regex_parsed WITH ("
                      "file_path = '../../Tests/FsiDataFiles/0.csv');";
  queryAndAssertException(
      query, "Foreign table options must contain a non-empty value for \"LINE_REGEX\".");
}

TEST_F(CreateForeignTableTest, RegexParserWrapperWithEmptyLineRegex) {
  std::string query = "CREATE FOREIGN TABLE test_foreign_table (t TEXT) "s +
                      "SERVER default_local_regex_parsed WITH (LINE_REGEX = '', "
                      "file_path = '../../Tests/FsiDataFiles/0.csv');";
  queryAndAssertException(
      query, "Foreign table options must contain a non-empty value for \"LINE_REGEX\".");
}

TEST_F(CreateForeignTableTest, RegexParserWrapperWithInvalidLineRegex) {
  std::string query = "CREATE FOREIGN TABLE test_foreign_table (t TEXT) "s +
                      "SERVER default_local_regex_parsed WITH (LINE_REGEX = '[', "
                      "file_path = '../../Tests/FsiDataFiles/0.csv');";
  queryAndAssertException(
      query,
      "Error parsing LINE_REGEX \"[\": Character set declaration starting with [ "
      "terminated prematurely - either no ] was found or the set had no content.  The "
      "error occurred while parsing the regular expression: '[>>>HERE>>>'.");
}

TEST_F(CreateForeignTableTest, RegexParserWrapperWithEmptyLineStartRegex) {
  std::string query = "CREATE FOREIGN TABLE test_foreign_table (t TEXT) "s +
                      "SERVER default_local_regex_parsed WITH (LINE_REGEX = '(.*)', "
                      "LINE_START_REGEX = '', "
                      "file_path = '../../Tests/FsiDataFiles/0.csv');";
  queryAndAssertException(query,
                          "Foreign table option \"LINE_START_REGEX\", when set, must "
                          "contain a non-empty value.");
}

TEST_F(CreateForeignTableTest, RegexParserWrapperWithInvalidLineStartRegex) {
  std::string query = "CREATE FOREIGN TABLE test_foreign_table (t TEXT) "s +
                      "SERVER default_local_regex_parsed WITH (LINE_REGEX = '(.*)', "
                      "LINE_START_REGEX = '[', "
                      "file_path = '../../Tests/FsiDataFiles/0.csv');";
  queryAndAssertException(
      query,
      "Error parsing LINE_START_REGEX \"[\": Character set declaration starting with [ "
      "terminated prematurely - either no ] was found or the set had no content.  The "
      "error occurred while parsing the regular expression: '[>>>HERE>>>'.");
}

TEST_F(CreateForeignTableTest, NonAppendModeWithFileRollOff) {
  std::string query = "CREATE FOREIGN TABLE test_foreign_table (t TEXT) "s +
                      "SERVER default_local_regex_parsed WITH ("
                      "ALLOW_FILE_ROLL_OFF = 'true', "
                      "file_path = '../../Tests/FsiDataFiles/0.csv');";
  queryAndAssertException(query,
                          "The \"ALLOW_FILE_ROLL_OFF\" option can only be set to 'true' "
                          "for foreign tables with append refresh updates.");
}

TEST_F(CreateForeignTableTest, LargeRefreshDateTime) {
  sql("CREATE FOREIGN TABLE test_foreign_table(col1 INTEGER) "
      "SERVER default_local_delimited WITH (file_path = '" +
      getTestFilePath() +
      "', refresh_interval='1H', refresh_start_date_time='3000-01-01T10:10:10Z', "
      "refresh_timing_type='SCHEDULED', refresh_update_type='APPEND');");
  resetCatalog();
  // Login again to force a catalog reload.
  loginAdmin();

  auto td = getCatalog().getMetadataForTable("test_foreign_table", false);
  ASSERT_NE(td, nullptr);

  auto foreign_table = dynamic_cast<const foreign_storage::ForeignTable*>(td);
  ASSERT_NE(foreign_table, nullptr);

  constexpr int64_t next_refresh_time_epoch{32503716610};
  ASSERT_EQ(foreign_table->next_refresh_time, next_refresh_time_epoch);

  auto stored_foreign_table =
      getCatalog().getForeignTableFromStorage(foreign_table->tableId);
  ASSERT_EQ(foreign_table->options, stored_foreign_table->options);
  ASSERT_EQ(foreign_table->next_refresh_time, stored_foreign_table->next_refresh_time);
}

#ifdef EE_FSI_ODBC
TEST_F(CreateForeignTableTest, ODBCAppend) {
  sql("CREATE SERVER test_server FOREIGN DATA WRAPPER odbc "
      "WITH (DATA_SOURCE_NAME = 'dsn_name');");
  sql("CREATE FOREIGN TABLE test_foreign_table (i INTEGER) SERVER test_server WITH "
      "(sql_select = 'SELECT * FROM bar', sql_order_by = 'some_column;', "
      "REFRESH_UPDATE_TYPE = 'APPEND');");
  assertOptionEquals("REFRESH_UPDATE_TYPE", "APPEND");
  assertOptionEquals("SQL_SELECT", "SELECT * FROM bar");
  assertOptionEquals("SQL_ORDER_BY", "some_column;");
}

TEST_F(CreateForeignTableTest, ODBCNoSql) {
  sql("CREATE SERVER test_server FOREIGN DATA WRAPPER odbc "
      "WITH (DATA_SOURCE_NAME = 'dsn_name');");
  queryAndAssertException(
      "CREATE FOREIGN TABLE test_foreign_table (i INTEGER) SERVER test_server;",
      "Foreign table options must contain a value for \"SQL_SELECT\".");
}

TEST_F(CreateForeignTableTest, ODBCWithBufferSizeOption) {
  sql("CREATE SERVER test_server FOREIGN DATA WRAPPER odbc "
      "WITH (DATA_SOURCE_NAME = 'dsn_name');");
  sql("CREATE FOREIGN TABLE test_foreign_table (i INTEGER) SERVER test_server WITH "
      "(sql_select = 'SELECT * from bar', sql_order_by = 'some_column', "
      "buffer_size = '4');");
  assertOptionEquals("BUFFER_SIZE", "4");
}

TEST_F(CreateForeignTableTest, ODBCWithInvalidBufferSizeOption) {
  sql("CREATE SERVER test_server FOREIGN DATA WRAPPER odbc "
      "WITH (DATA_SOURCE_NAME = 'dsn_name');");
  queryAndAssertException(
      "CREATE FOREIGN TABLE test_foreign_table (i INTEGER) SERVER test_server WITH "
      "(sql_select = 'SELECT * from bar', sql_order_by = 'some_column', "
      "buffer_size = '-1');",
      "Can not parse string '-1' into a positive integer while validating "
      "option 'BUFFER_SIZE'");
}

#endif
#if defined(HAVE_AWS_S3)

class CreateS3ForeignTableTest : public CreateForeignTableTest {
  void SetUp() override {
    CreateForeignTableTest::SetUp();
    g_enable_s3_fsi = true;
    sql("CREATE SERVER test_server FOREIGN DATA WRAPPER delimited_file WITH "
        "(storage_type = "
        "'AWS_S3', s3_bucket = 'test_bucket', aws_region = 'test_region');");
    sql("CREATE SERVER test_server_ce FOREIGN DATA WRAPPER delimited_file WITH "
        "(storage_type = "
        "'AWS_S3', s3_bucket = 'test_bucket', aws_region = 'test_region', "
        "s3_endpoint='test_endpoint');");
  }

  void TearDown() override { CreateForeignTableTest::TearDown(); }
};

TEST_F(CreateS3ForeignTableTest, InvalidS3AccessType) {
  std::string query = "CREATE FOREIGN TABLE test_foreign_table (t TEXT) "s +
                      "SERVER test_server WITH (S3_ACCESS_TYPE = 'Invalid_Type', "
                      "file_path = '../../Tests/FsiDataFiles/0.csv');";
  queryAndAssertException(
      query,
      "Invalid value provided for the \"S3_ACCESS_TYPE\" option. Value must "
      "be one of the following: S3_DIRECT, S3_SELECT.");
}

TEST_F(CreateS3ForeignTableTest, S3AccessTypeDirect) {
  std::string query = "CREATE FOREIGN TABLE test_foreign_table (t TEXT) "s +
                      "SERVER test_server WITH (S3_ACCESS_TYPE = 'S3_DIRECT', "
                      "file_path = '../../Tests/FsiDataFiles/0.csv');";
  sql(query);
}

TEST_F(CreateS3ForeignTableTest, S3AccessTypeSelect) {
  std::string query = "CREATE FOREIGN TABLE test_foreign_table (t TEXT) "s +
                      "SERVER test_server WITH (S3_ACCESS_TYPE = 'S3_SELECT', "
                      "file_path = '../../Tests/FsiDataFiles/0.csv');";
  sql(query);
}

TEST_F(CreateS3ForeignTableTest, S3SelectAndFileRollOff) {
  std::string query = "CREATE FOREIGN TABLE test_foreign_table (t TEXT) "s +
                      "SERVER test_server WITH (S3_ACCESS_TYPE = 'S3_SELECT', "
                      "REFRESH_UPDATE_TYPE = 'append', ALLOW_FILE_ROLL_OFF = 'true', "
                      "file_path = '../../Tests/FsiDataFiles/0.csv');";
  queryAndAssertException(
      query, "File roll off is not currently supported with S3 select access type.");
}

TEST_F(CreateS3ForeignTableTest, S3SelectAndCustomEndpoint) {
  std::string query = "CREATE FOREIGN TABLE test_foreign_table (t TEXT) "s +
                      "SERVER test_server_ce WITH (S3_ACCESS_TYPE = 'S3_SELECT', "
                      "file_path = '../../Tests/FsiDataFiles/0.csv');";
  queryAndAssertException(query,
                          "S3_SELECT is not supported when using custom s3 endpoints.");
}

class S3SelectDisallowedTypeTest : public CreateS3ForeignTableTest,
                                   public testing::WithParamInterface<std::string> {};

TEST_P(S3SelectDisallowedTypeTest, S3Select) {
  std::string query = "CREATE FOREIGN TABLE test_foreign_table (g " + GetParam() + ") "s +
                      "SERVER test_server WITH (S3_ACCESS_TYPE = 'S3_SELECT', "
                      "file_path = '../../Tests/FsiDataFiles/0.csv');";
  queryAndAssertException(
      query,
      "Geo Types and Array Types not currently supported with S3_ACCESS_TYPE "
      ": S3_SELECT. Please use S3_ACCESS_TYPE : S3_DIRECT");
}

INSTANTIATE_TEST_SUITE_P(DisallowedTypes,
                         S3SelectDisallowedTypeTest,
                         ::testing::Values("POINT",
                                           "LINESTRING",
                                           "POLYGON",
                                           "MULTIPOLYGON",
                                           "INT []",
                                           "INT [4]"));

#endif  // defined(HAVE_AWS_S3)

class CreateTableInThrift : public DBHandlerTestFixture {
 protected:
  void SetUp() override {
    DBHandlerTestFixture::SetUp();
    sql("DROP TABLE IF EXISTS test_table");
  }

  void TearDown() override {
    sql("DROP TABLE IF EXISTS test_table");
    DBHandlerTestFixture::TearDown();
  }
};

TEST_F(CreateTableInThrift, ThriftCreateTableWithDefaults) {
  auto [handler, session] = getDbHandlerAndSessionId();
  TColumnType c1, c2, c3;
  c1.col_id = 1;
  c1.col_name = "idx";
  c1.col_type.type = TDatumType::INT;
  c2.col_id = 2;
  c2.col_name = "s";
  c2.col_type.type = TDatumType::STR;
  c2.__set_default_value("'default str'");
  c3.col_id = 3;
  c3.col_name = "sa";
  c3.col_type.is_array = true;
  c3.col_type.type = TDatumType::STR;
  c3.col_type.encoding = TEncodingType::DICT;
  c3.__set_default_value("ARRAY['a', 'b', 'c']");
  TRowDescriptor row_desc = {c1, c2, c3};
  handler->create_table(session, "test_table", row_desc);
  TTableDetails details;
  handler->get_table_details(details, session, "test_table");
  auto created_row_desc = details.row_desc;
  EXPECT_EQ(created_row_desc.size(), row_desc.size());
  for (size_t i = 0; i < row_desc.size(); ++i) {
    EXPECT_EQ(created_row_desc[i].col_name, row_desc[i].col_name);
    EXPECT_EQ(created_row_desc[i].default_value, row_desc[i].default_value);
    EXPECT_EQ(created_row_desc[i].col_type.is_array, row_desc[i].col_type.is_array);
    EXPECT_EQ(created_row_desc[i].col_type.type, row_desc[i].col_type.type);
  }
}

TEST_F(CreateTableInThrift, ThriftCreateTableDifferentEncodings) {
  struct ColumnDef {
    TDatumType::type type;
    TEncodingType::type encoding;
    int comp_param;
  };
  const vector<ColumnDef> columns = {{TDatumType::TINYINT, TEncodingType::NONE, 0},
                                     {TDatumType::SMALLINT, TEncodingType::NONE, 0},
                                     {TDatumType::SMALLINT, TEncodingType::FIXED, 8},
                                     {TDatumType::INT, TEncodingType::NONE, 0},
                                     {TDatumType::INT, TEncodingType::FIXED, 8},
                                     {TDatumType::INT, TEncodingType::FIXED, 16},
                                     {TDatumType::BIGINT, TEncodingType::NONE, 0},
                                     {TDatumType::BIGINT, TEncodingType::FIXED, 8},
                                     {TDatumType::BIGINT, TEncodingType::FIXED, 16},
                                     {TDatumType::BIGINT, TEncodingType::FIXED, 32},
                                     {TDatumType::FLOAT, TEncodingType::NONE, 0},
                                     {TDatumType::DOUBLE, TEncodingType::NONE, 0},
                                     {TDatumType::DECIMAL, TEncodingType::NONE, 0},
                                     {TDatumType::STR, TEncodingType::NONE, 0},
                                     {TDatumType::STR, TEncodingType::DICT, 8},
                                     {TDatumType::STR, TEncodingType::DICT, 16},
                                     {TDatumType::STR, TEncodingType::DICT, 32},
                                     {TDatumType::TIME, TEncodingType::NONE, 0},
                                     {TDatumType::TIME, TEncodingType::FIXED, 32},
                                     {TDatumType::TIMESTAMP, TEncodingType::NONE, 0},
                                     {TDatumType::TIMESTAMP, TEncodingType::FIXED, 32},
                                     {TDatumType::DATE, TEncodingType::DATE_IN_DAYS, 16},
                                     {TDatumType::DATE, TEncodingType::DATE_IN_DAYS, 32},
                                     {TDatumType::BOOL, TEncodingType::NONE, 0},
                                     {TDatumType::POINT, TEncodingType::NONE, 0},
                                     {TDatumType::LINESTRING, TEncodingType::NONE, 0},
                                     {TDatumType::POLYGON, TEncodingType::NONE, 0},
                                     {TDatumType::MULTIPOLYGON, TEncodingType::NONE, 0}};
  TRowDescriptor row_desc;
  for (size_t i = 0; i < columns.size(); ++i) {
    TColumnType c;
    c.col_name = "c" + to_string(i);
    c.col_type.type = columns[i].type;
    c.col_type.encoding = columns[i].encoding;
    c.col_type.comp_param = columns[i].comp_param;
    if (c.col_type.type == TDatumType::POINT ||
        c.col_type.type == TDatumType::LINESTRING ||
        c.col_type.type == TDatumType::POLYGON ||
        c.col_type.type == TDatumType::MULTIPOLYGON) {
      c.col_type.precision = static_cast<int>(SQLTypes::kGEOGRAPHY);
    }
    row_desc.push_back(move(c));
  }
  auto [handler, session] = getDbHandlerAndSessionId();
  handler->create_table(session, "test_table", row_desc);
  TTableDetails details;
  handler->get_table_details(details, session, "test_table");
  auto created_row_desc = details.row_desc;
  EXPECT_EQ(created_row_desc.size(), row_desc.size());
  for (size_t i = 0; i < row_desc.size(); ++i) {
    EXPECT_EQ(created_row_desc[i].col_name, row_desc[i].col_name);
    EXPECT_EQ(created_row_desc[i].col_type.type, row_desc[i].col_type.type);
    EXPECT_EQ(created_row_desc[i].col_type.encoding, row_desc[i].col_type.encoding);
    EXPECT_EQ(created_row_desc[i].col_type.comp_param, row_desc[i].col_type.comp_param);
  }
}

class DropTableTest : public CreateAndDropTableDdlTest,
                      public testing::WithParamInterface<ddl_utils::TableType> {
 protected:
  void SetUp() override {
    CreateAndDropTableDdlTest::SetUp();
    sql(getCreateTableQuery(GetParam(), "test_table", "(col1 INTEGER)", true));
    dropTestUser();
  }

  void TearDown() override {
    dropTestUser();
    CreateAndDropTableDdlTest::TearDown();
  }
};

TEST_P(DropTableTest, ExistingTable) {
  sql(getDropTableQuery(GetParam(), "test_table"));
  ASSERT_EQ(nullptr, getCatalog().getMetadataForTable("test_table", false));
}

TEST_P(DropTableTest, NonExistingTableWithIfExists) {
  sql(getDropTableQuery(GetParam(), "test_table"));
  sql(getDropTableQuery(GetParam(), "test_table", true));

  ASSERT_EQ(nullptr, getCatalog().getMetadataForTable("test_table", false));
}

TEST_P(DropTableTest, NonExistentTableWithoutIfExists) {
  std::string query = getDropTableQuery(GetParam(), "test_table_2");
  queryAndAssertException(query,
                          "Table/View test_table_2 for catalog " +
                              shared::kDefaultDbName + " does not exist.");
}

TEST_P(DropTableTest, UnauthorizedUser) {
  createTestUser();
  login("test_user", "test_pass");
  std::string query = getDropTableQuery(GetParam(), "test_table");

  if (GetParam() == ddl_utils::TableType::FOREIGN_TABLE) {
    queryAndAssertException(query,
                            "Foreign table \"test_table\" will not be "
                            "dropped. User has no DROP TABLE privileges.");
  } else {
    queryAndAssertException(query,
                            "Table test_table will not be dropped. User has "
                            "no proper privileges.");
  }

  loginAdmin();
  sql(getDropTableQuery(GetParam(), "test_table"));
}

TEST_P(DropTableTest, AuthorizedUser) {
  createTestUser();
  sql("GRANT DROP ON TABLE test_table TO test_user;");
  login("test_user", "test_pass");

  sql(getDropTableQuery(GetParam(), "test_table"));

  ASSERT_EQ(nullptr, getCatalog().getMetadataForTable("test_table", false));
}

TEST_P(CreateTableTest, InvalidSyntax) {
  std::string query = getCreateTableQuery(
      GetParam(), "test_table", "(str TEXT ENCODING DICT(8), f FLOAT i INTEGER)");
  try {
    sql(query);
    FAIL() << "An exception should have been thrown for this test case.";
  } catch (const TDBException& e) {
    if (GetParam() == ddl_utils::TableType::FOREIGN_TABLE) {
      ASSERT_TRUE(e.error_msg.find("SQL Error") != std::string::npos);
    }
  }
}

TEST_P(CreateTableTest, InvalidColumnDefinition) {
  std::string query =
      getCreateTableQuery(GetParam(), "test_table", "(str TEXT ENCODING DICT(8), test)");
  try {
    sql(query);
    FAIL() << "An exception should have been thrown for this test case.";
  } catch (const TDBException& e) {
    if (GetParam() == ddl_utils::TableType::TABLE) {
      ASSERT_TRUE(e.error_msg.find("Column definition for table test_table") !=
                  std::string::npos);
    }
  }
}

TEST_P(CreateTableTest, RealAlias) {
  // TODO(vancouver: support for FSI)
  if (GetParam() == ddl_utils::TableType::FOREIGN_TABLE) {
    LOG(ERROR) << "REAL alias not yet supported for FSI.";
    return;
  }

  std::string query = getCreateTableQuery(GetParam(), "test_table", "(f REAL)");
  sql(query);
  auto td = getCatalog().getMetadataForTable("test_table", false);
  ASSERT_TRUE(td);
  auto cd = getCatalog().getMetadataForColumn(td->tableId, "f");
  ASSERT_TRUE(cd);
  ASSERT_EQ(cd->columnType.get_type(), kFLOAT);
}

TEST_P(CreateTableTest, CreateOrReplaceTable) {
  auto query =
      getCreateTableQuery(GetParam(), "test_table", "(idx INTEGER)", false, true);
  // using a partial exception for the sake of brevity
  if (GetParam() == ddl_utils::TableType::FOREIGN_TABLE) {
    queryAndAssertPartialException(
        query,
        R"(SQL Error: Encountered "FOREIGN" at line 1, column 19.
Was expecting:
    "MODEL" ...)");
  } else {
    queryAndAssertPartialException(query,
                                   R"(SQL Error: Encountered "TABLE" at line 1, column 19.
Was expecting:
    "MODEL" ...)");
  }
}

TEST_P(CreateTableTest, CreateOrReplaceTemporaryTable) {
  if (GetParam() == ddl_utils::TableType::FOREIGN_TABLE) {
    GTEST_SKIP() << "Foreign tables can't be temporary.";
  }
  auto query =
      getCreateTableQuery(GetParam(), "test_table", "(idx INTEGER)", false, true, true);
  // using a partial exception for the sake of brevity
  queryAndAssertPartialException(
      query,
      R"(SQL Error: Encountered "TEMPORARY" at line 1, column 19.
Was expecting:
    "MODEL" ...)");
}

TEST_P(CreateTableTest, CreateOrReplaceView) {
  sql(getCreateTableQuery(GetParam(), "test_table", "(idx INTEGER)"));
  auto query =
      std::string("CREATE OR REPLACE VIEW test_view AS SELECT * FROM test_table");
  // using a partial exception for the sake of brevity
  queryAndAssertPartialException(query,
                                 R"(SQL Error: Encountered "VIEW" at line 1, column 19.
Was expecting:
    "MODEL" ...)");
}

INSTANTIATE_TEST_SUITE_P(CreateAndDropTableDdlTest,
                         DropTableTest,
                         testing::Values(ddl_utils::TableType::TABLE,
                                         ddl_utils::TableType::FOREIGN_TABLE),
                         [](const auto& param_info) {
                           if (param_info.param == ddl_utils::TableType::TABLE) {
                             return "Table";
                           }
                           if (param_info.param == ddl_utils::TableType::FOREIGN_TABLE) {
                             return "ForeignTable";
                           }
                           throw std::runtime_error{"Unexpected parameter type"};
                         });

class DropTableTypeMismatchTest : public CreateAndDropTableDdlTest {};

TEST_F(DropTableTypeMismatchTest, Table_DropCommandForOtherTableTypes) {
  sql(getCreateTableQuery(ddl_utils::TableType::TABLE, "test_table", "(col1 INTEGER)"));

  queryAndAssertException("DROP VIEW test_table;",
                          "test_table is a table. Use DROP TABLE.");
  queryAndAssertException("DROP FOREIGN TABLE test_table;",
                          "test_table is a table. Use DROP TABLE.");

  sql("DROP table test_table;");
  ASSERT_EQ(nullptr, getCatalog().getMetadataForTable("test_table", false));
}

TEST_F(DropTableTypeMismatchTest, View_DropCommandForOtherTableTypes) {
  sql(getCreateTableQuery(ddl_utils::TableType::TABLE, "test_table", "(col1 INTEGER)"));
  sql("CREATE VIEW test_view AS SELECT * FROM test_table;");

  queryAndAssertException("DROP table test_view;", "test_view is a view. Use DROP VIEW.");
  queryAndAssertException("DROP FOREIGN TABLE test_view;",
                          "test_view is a view. Use DROP VIEW.");

  sql("DROP VIEW test_view;");
  ASSERT_EQ(nullptr, getCatalog().getMetadataForTable("test_view", false));
  sql("DROP TABLE test_table");
}

TEST_F(DropTableTypeMismatchTest, ForeignTable_DropCommandForOtherTableTypes) {
  sql(getCreateTableQuery(
      ddl_utils::TableType::FOREIGN_TABLE, "test_foreign_table", "(col1 INTEGER)"));

  queryAndAssertException(
      "DROP table test_foreign_table;",
      "test_foreign_table is a foreign table. Use DROP FOREIGN TABLE.");
  queryAndAssertException(
      "DROP VIEW test_foreign_table;",
      "test_foreign_table is a foreign table. Use DROP FOREIGN TABLE.");

  sql("DROP FOREIGN TABLE test_foreign_table;");
  ASSERT_EQ(nullptr, getCatalog().getMetadataForTable("test_foreign_table", false));
}

class DropForeignTableTest : public CreateAndDropTableDdlTest {
 protected:
  void SetUp() override {
    CreateAndDropTableDdlTest::SetUp();
    sql("DROP FOREIGN TABLE IF EXISTS test_foreign_table;");
  }

  void TearDown() override {
    g_enable_fsi = true;
    sql("DROP FOREIGN TABLE IF EXISTS test_foreign_table;");
    CreateAndDropTableDdlTest::TearDown();
  }
};

TEST_F(DropForeignTableTest, FsiDisabled) {
  sql(getCreateTableQuery(
      ddl_utils::TableType::FOREIGN_TABLE, "test_foreign_table", "(col1 INTEGER)"));

  g_enable_fsi = false;
  queryAndAssertException(
      "DROP table test_foreign_table;",
      "test_foreign_table is a foreign table. Use DROP FOREIGN TABLE.");
}

class CreateViewUnsupportedTest : public CreateAndDropTableDdlTest {
 protected:
  void SetUp() override {
    CreateAndDropTableDdlTest::SetUp();
    sql(getDropTableQuery(ddl_utils::TableType::TABLE, "test_table", true));
    dropTestUser();
  }

  void TearDown() override {
    g_enable_fsi = true;
    sql(getDropTableQuery(ddl_utils::TableType::TABLE, "test_table", true));
    dropTestUser();
    CreateAndDropTableDdlTest::TearDown();
  }
};

TEST_F(CreateViewUnsupportedTest, Basics) {
  sql(getCreateTableQuery(
      ddl_utils::TableType::TABLE, "test_table", "(col1 INTEGER, col2 FLOAT)"));
  queryAndAssertException(
      "CREATE VIEW showcreateviewtest (c1, c2) AS SELECT * FROM showcreatetabletest;",
      "SQL Error: Column list aliases in views are not yet supported.");
}

class CreateNonReservedKeywordsTest : public CreateAndDropTableDdlTest {
 protected:
  void SetUp() override {
    CreateAndDropTableDdlTest::SetUp();
    sql(getDropTableQuery(ddl_utils::TableType::TABLE, "test_table", true));
    dropTestUser();
  }

  void TearDown() override {
    g_enable_fsi = true;
    sql(getDropTableQuery(ddl_utils::TableType::TABLE, "test_table", true));
    dropTestUser();
    CreateAndDropTableDdlTest::TearDown();
  }
};

TEST_F(CreateNonReservedKeywordsTest, NonReservedKeywords) {
  sql(getCreateTableQuery(
      ddl_utils::TableType::TABLE,
      "test_table",
      R"((QUERY text, QUERIES text, SESSIONS int[], TABLES text[], databases DECIMAL(6, 2), servers int, mapping int, owner float, rename double, disk point, cache polygon, stored date))"));
  sql("SELECT query FROM test_table LIMIT 1");
}

TEST_F(CreateNonReservedKeywordsTest, NonReservedAndReserved) {
  EXPECT_ANY_THROW(sql(getCreateTableQuery(
      ddl_utils::TableType::TABLE,
      "test_table",
      R"((POLYGON INT, QUERY text, QUERIES text, SESSIONS int[], TABLES text[], databases DECIMAL(6, 2), servers int, mapping int, owner float, rename double, disk point, cache polygon))")));
}

TEST_F(CreateNonReservedKeywordsTest, NonReservedRename) {
  sql(getCreateTableQuery(ddl_utils::TableType::TABLE, "test_table", R"((QUERY text))"));
  sql("ALTER TABLE test_table RENAME COLUMN QUERY to virtual;");
}

class RenameTableTest : public CreateAndDropTableDdlTest {
 protected:
  void SetUp() override {
    CreateAndDropTableDdlTest::SetUp();

    sql("DROP VIEW IF EXISTS AVIEW");
    sql("DROP VIEW IF EXISTS BVIEW");
    sql(getDropTableQuery(ddl_utils::TableType::TABLE, "A", true));
    sql(getDropTableQuery(ddl_utils::TableType::TABLE, "B", true));
    sql(getDropTableQuery(ddl_utils::TableType::TABLE, "C", true));
    sql(getDropTableQuery(ddl_utils::TableType::TABLE, "D", true));
    sql(getDropTableQuery(ddl_utils::TableType::TABLE, "E", true));
    sql(getDropTableQuery(ddl_utils::TableType::TABLE, "F", true));
    sql(getDropTableQuery(ddl_utils::TableType::TABLE, "G", true));
    sql(getDropTableQuery(ddl_utils::TableType::TABLE, "H", true));
    dropTestUser();

    sql("CREATE TABLE A (Name text);");
    sql("INSERT INTO  A (Name) values ('A');");

    sql("CREATE TABLE B (Name text);");
    sql("INSERT INTO  B (Name) values ('B');");

    sql("CREATE TABLE C (Name text);");
    sql("INSERT INTO  C (Name) values ('C');");

    sql("CREATE TABLE D (Name text);");
    sql("INSERT INTO  D (Name) values ('D');");

    sql("CREATE TABLE E (Name text);");
    sql("INSERT INTO  E (Name) values ('E');");

    // test rename VIEW which uses same machinery
    sql("CREATE VIEW AVIEW as SELECT * FROM A;");
    sql("CREATE VIEW BVIEW as SELECT * FROM B;");
  }

  void TearDown() override {
    g_enable_fsi = true;
    sql("DROP VIEW IF EXISTS AVIEW");
    sql("DROP VIEW IF EXISTS BVIEW");
    sql(getDropTableQuery(ddl_utils::TableType::TABLE, "A", true));
    sql(getDropTableQuery(ddl_utils::TableType::TABLE, "B", true));
    sql(getDropTableQuery(ddl_utils::TableType::TABLE, "C", true));
    sql(getDropTableQuery(ddl_utils::TableType::TABLE, "D", true));
    sql(getDropTableQuery(ddl_utils::TableType::TABLE, "E", true));

    dropTestUser();

    CreateAndDropTableDdlTest::TearDown();
  }
};

TEST_F(RenameTableTest, SimpleRename) {
  // rename
  sql("RENAME TABLE A to F;");
  sql("RENAME TABLE B to G, C to H;");

  // verify
  sqlAndCompareResult("SELECT count(*) FROM F WHERE Name = 'A';", {{i(1)}});
  sqlAndCompareResult("SELECT count(*) FROM G WHERE Name = 'B';", {{i(1)}});
  sqlAndCompareResult("SELECT count(*) FROM H WHERE Name = 'C';", {{i(1)}});

  // reset
  sql("RENAME TABLE F TO A, G TO B, H TO C;");
}

TEST_F(RenameTableTest, RenameCommitsDespiteMissingInvalidationReply) {
  auto& cat = getCatalog();
  const auto original = cat.getMetadataForTable("A", false);
  ASSERT_NE(nullptr, original);
  {
    auto old_calcite = cat.getCalciteMgr();
    cat.setCalciteMgr(std::make_shared<MockCalcite>());
    ScopeGuard scope = [&] { cat.setCalciteMgr(old_calcite); };
    ASSERT_NO_THROW(sql("RENAME TABLE A TO F;"));
    EXPECT_EQ(nullptr, cat.getMetadataForTable("A", false));
    EXPECT_EQ(original, cat.getMetadataForTable("F", false));
  }
  sql("RENAME TABLE F TO A;");
  sqlAndCompareResult("SELECT count(*) FROM A WHERE Name = 'A';", {{i(1)}});
}

TEST_F(RenameTableTest, SwapRename) {
  // swap
  sql("RENAME TABLE D to E, E to D");

  // verify
  sqlAndCompareResult("SELECT count(*) FROM D WHERE Name = 'E';", {{i(1)}});
  sqlAndCompareResult("SELECT count(*) FROM E WHERE Name = 'D';", {{i(1)}});

  // rotate
  sql("RENAME TABLE A TO B, B TO C, C TO A");

  // verify
  sqlAndCompareResult("SELECT count(*) FROM A WHERE Name = 'C';", {{i(1)}});
  sqlAndCompareResult("SELECT count(*) FROM B WHERE Name = 'A';", {{i(1)}});
  sqlAndCompareResult("SELECT count(*) FROM C WHERE Name = 'B';", {{i(1)}});

  // reset
  sql("RENAME TABLE D TO E, E TO D;");
  sql("RENAME TABLE C TO B, B TO A, A TO C;");
}

TEST_F(RenameTableTest, SwapRenameRequiresPrivilegesOnEveryTable) {
  createTestUser();
  sql("GRANT ALTER ON TABLE A TO test_user;");

  login("test_user", "test_pass");
  queryAndAssertException("RENAME TABLE A TO B, B TO A;",
                          "Current user does not have the privilege to alter table: B");

  loginAdmin();
}

TEST_F(RenameTableTest, ErrorChecks) {
  // ERROR, expect no change, as would trigger an overwrite of B

  executeLambdaAndAssertException(
      [] { sql("RENAME TABLE A to B"); },
      "Error: Attempted to overwrite and lose data in table: 'B'");

  // verify no change
  sqlAndCompareResult("SELECT count(*) FROM A WHERE Name = 'A';", {{i(1)}});
  sqlAndCompareResult("SELECT count(*) FROM B WHERE Name = 'B';", {{i(1)}});

  // ERROR, expect no change, as would trigger an overwrite
  executeLambdaAndAssertException(
      [] { sql("RENAME TABLE A to C, B TO C"); },
      "Error: Attempted to overwrite and lose data in table: 'C'");

  // verify no name change
  sqlAndCompareResult("SELECT count(*) FROM A WHERE Name = 'A';", {{i(1)}});
  sqlAndCompareResult("SELECT count(*) FROM B WHERE Name = 'B';", {{i(1)}});

  // ERROR, expect no change, table Z is non-existant
  executeLambdaAndAssertException([] { sql("RENAME TABLE Z TO A"); },
                                  "Source table 'Z' does not exist.");

  // verify
  sqlAndCompareResult("SELECT count(*) FROM A WHERE Name = 'A';", {{i(1)}});
}

TEST_F(RenameTableTest, RenameViews) {
  sql("RENAME TABLE AVIEW to XVIEW;");
  sql("ALTER TABLE BVIEW RENAME TO ZVIEW;");

  sqlAndCompareResult("SELECT count(*) FROM XVIEW WHERE Name = 'A';", {{i(1)}});
  sqlAndCompareResult("SELECT count(*) FROM ZVIEW WHERE Name = 'B';", {{i(1)}});

  // reset
  sql("RENAME TABLE XVIEW to AVIEW;");
  sql("ALTER TABLE ZVIEW RENAME TO BVIEW;");
}

class CreateShardedTableTest : public CreateAndDropTableDdlTest {
  void SetUp() override {
    CreateAndDropTableDdlTest::SetUp();
    sql("DROP TABLE IF EXISTS test_table;");
  }

  void TearDown() override {
    sql("DROP TABLE IF EXISTS test_table;");
    CreateAndDropTableDdlTest::TearDown();
  }
};

TEST_F(CreateShardedTableTest, ShardedTableName) {
  sql("CREATE TABLE test_table (i INT, SHARD KEY(i)) WITH "
      "(shard_count = 2);");

  auto& catalog = getCatalog();
  auto logical_table = catalog.getMetadataForTable("test_table", false);
  ASSERT_NE(logical_table, nullptr);
  ASSERT_EQ(2, logical_table->nShards);
  ASSERT_EQ(-1, logical_table->shard);
  ASSERT_EQ("test_table", logical_table->tableName);

  auto physical_tables = catalog.getPhysicalTablesDescriptors(logical_table);
  ASSERT_EQ(static_cast<size_t>(2), physical_tables.size());

  ASSERT_NE(physical_tables[0], nullptr);
  ASSERT_EQ(2, physical_tables[0]->nShards);
  ASSERT_EQ(0, physical_tables[0]->shard);
  ASSERT_EQ("test_table_shard_#1", physical_tables[0]->tableName);

  ASSERT_NE(physical_tables[1], nullptr);
  ASSERT_EQ(2, physical_tables[1]->nShards);
  ASSERT_EQ(1, physical_tables[1]->shard);
  ASSERT_EQ("test_table_shard_#2", physical_tables[1]->tableName);
}

class ShardedRenameTest : public CreateShardedTableTest,
                          public testing::WithParamInterface<bool> {};

TEST_P(ShardedRenameTest, LeavesShardFragmentersUnopened) {
  sql("CREATE TABLE test_table (i INT, SHARD KEY(i)) WITH (shard_count = 2);");
  sql("INSERT INTO test_table VALUES (1), (2);");
  ScopeGuard cleanup = [&] { sql("DROP TABLE IF EXISTS renamed_sharded;"); };

  auto& catalog = getCatalog();
  const auto* td = catalog.getMetadataForTable("test_table", false);
  ASSERT_NE(td, nullptr);
  const auto shards = catalog.getPhysicalTablesDescriptors(td, false);
  ASSERT_EQ(shards.size(), 2u);
  for (const auto* shard : shards) {
    catalog.removeFragmenterForTable(shard->tableId);
  }

  if (GetParam()) {
    sql("RENAME TABLE test_table TO renamed_sharded;");
  } else {
    catalog.renameTable(td, "renamed_sharded");
  }

  const auto* renamed = catalog.getMetadataForTable("renamed_sharded", false);
  ASSERT_NE(renamed, nullptr);
  const auto renamed_shards = catalog.getPhysicalTablesDescriptors(renamed, false);
  ASSERT_EQ(renamed_shards.size(), 2u);
  for (const auto* shard : renamed_shards) {
    EXPECT_EQ(shard->fragmenter, nullptr) << shard->tableName;
  }
  sqlAndCompareResult("SELECT i FROM renamed_sharded ORDER BY i;", {{i(1)}, {i(2)}});
}

INSTANTIATE_TEST_SUITE_P(CatalogAndSql, ShardedRenameTest, testing::Bool());

class MaxRollbackEpochsTest : public CreateAndDropTableDdlTest {
 protected:
  void SetUp() override {
    CreateAndDropTableDdlTest::SetUp();
    sql("DROP TABLE IF EXISTS test_table;");
  }

  void TearDown() override {
    sql("DROP TABLE IF EXISTS test_table;");
    CreateAndDropTableDdlTest::TearDown();
  }

  void assertEpochCeilingAndFloor(int64_t epoch_ceiling, int64_t epoch_floor) {
    TQueryResult result;
    sql(result, "show table details test_table;");

    ASSERT_EQ("max_epoch", result.row_set.row_desc[9].col_name);
    ASSERT_EQ(epoch_ceiling, result.row_set.columns[9].data.int_col[0]);

    ASSERT_EQ("min_epoch_floor", result.row_set.row_desc[10].col_name);
    ASSERT_EQ(epoch_floor, result.row_set.columns[10].data.int_col[0]);
  }
};

TEST_F(MaxRollbackEpochsTest, CreateTableDefaultValue) {
  sql("CREATE TABLE test_table (col1 INTEGER);");

  auto& catalog = getCatalog();
  auto table = catalog.getMetadataForTable("test_table", false);
  ASSERT_EQ(table->maxRollbackEpochs, DEFAULT_MAX_ROLLBACK_EPOCHS);

  // Sanity test to ensure that default max_rollback_epoch is in effect
  for (int i = 0; i < DEFAULT_MAX_ROLLBACK_EPOCHS; i++) {
    sql("INSERT INTO test_table VALUES (10);");
  }
  assertEpochCeilingAndFloor(DEFAULT_MAX_ROLLBACK_EPOCHS, 0);

  sql("INSERT INTO test_table VALUES (10);");
  assertEpochCeilingAndFloor(DEFAULT_MAX_ROLLBACK_EPOCHS + 1, 1);
}

class DefaultValuesTest : public DBHandlerTestFixture {
 protected:
  void SetUp() override {
    DBHandlerTestFixture::SetUp();
    sql("DROP TABLE IF EXISTS defval_tbl");
  }
  void TearDown() override {
    sql("DROP TABLE IF EXISTS defval_tbl");
    DBHandlerTestFixture::TearDown();
  }

  void insertDefaultValues() {
    EXPECT_NO_THROW(sql("INSERT INTO defval_tbl(idx) values(1)"));
  }

  void insertNotDefaultValues() {
    EXPECT_NO_THROW(
        sql("INSERT INTO defval_tbl(idx, i, big_i, null_i, int_a, text_a,"
            "t, dt, ls, p, d) values(2, 15, 314958735, NULL, "
            "ARRAY[4, 5, 6], ARRAY['b', 'c'],"
            "'World', '!!!', 'LINESTRING (2 2,3 3, 4 4)',"
            "'POINT (2 3)', '2012-11-24')"));
  }

  void verifyData() {
    sqlAndCompareResult("SELECT * FROM defval_tbl WHERE idx = 1", default_values);
    sqlAndCompareResult("SELECT * FROM defval_tbl WHERE idx = 2", not_default_values);
  }

  const std::vector<std::vector<NullableTargetValue>> default_values = {
      {i(1),
       i(14),
       i(314958734),
       Null,
       array({i(1), i(2), i(3)}),
       array({"a", "b"}),
       "Hello",
       "World",
       "LINESTRING (1 1,2 2,3 3)",
       "POINT (1 2)",
       "2011-10-23"}};

  const std::vector<std::vector<NullableTargetValue>> not_default_values = {
      {i(2),
       i(15),
       i(314958735),
       Null,
       array({i(4), i(5), i(6)}),
       array({"b", "c"}),
       "World",
       "!!!",
       "LINESTRING (2 2,3 3,4 4)",
       "POINT (2 3)",
       "2012-11-24"}};

  std::string col_defs =
      "i integer default 14,"
      "big_i bigint default 314958734,"
      "null_i integer,"
      "int_a integer[] default ARRAY[1, 2, 3],"
      "text_a text[] default ARRAY['a', 'b'],"
      "t text default 'Hello' encoding none ,"
      "dt text default 'World' encoding dict,"
      "ls LINESTRING default 'LINESTRING (1 1,2 2,3 3)',"
      "p POINT default 'POINT (1 2)',"
      "d date default '2011-10-23'";
};

TEST_F(DefaultValuesTest, CreateTableTest) {
  std::string create_table_query =
      "CREATE TABLE defval_tbl (idx integer, " + col_defs + ")";
  sql(create_table_query);
  insertNotDefaultValues();
  insertDefaultValues();
  verifyData();
}

TEST_F(DefaultValuesTest, AlterAfterInsert) {
  std::string create_table_query = "CREATE TABLE defval_tbl (idx integer)";
  sql(create_table_query);
  insertDefaultValues();
  std::string alter_table_query = "ALTER TABLE defval_tbl ADD " + col_defs;
  sql(alter_table_query);
  insertNotDefaultValues();
  verifyData();
}

TEST_F(DefaultValuesTest, InsertAfterAlter) {
  std::string create_table_query = "CREATE TABLE defval_tbl (idx integer)";
  sql(create_table_query);
  std::string alter_table_query = "ALTER TABLE defval_tbl ADD " + col_defs;
  sql(alter_table_query);
  insertDefaultValues();
  insertNotDefaultValues();
  verifyData();
}

TEST_F(DefaultValuesTest, AllowDefaultOnShardedKey) {
  sql("CREATE TABLE defval_tbl (i INTEGER default -1, key text "
      "default 'default', shard key(i)) with (shard_count = 2)");
  sql("INSERT INTO defval_tbl(i, key) VALUES (1, 'Foo')");
  sql("INSERT INTO defval_tbl(key) VALUES ('Bar')");
  sqlAndCompareResult("SELECT i FROM defval_tbl WHERE key = 'Foo'", {{i(1)}});
  sqlAndCompareResult("SELECT i FROM defval_tbl WHERE key = 'Bar'", {{i(-1)}});
}

TEST_F(DefaultValuesTest, DefaultAllowsNulls) {
  std::vector<std::string> create_sqls = {
      "CREATE TABLE defval_tbl (idx INTEGER, a INTEGER DEFAULT 12)",
      "CREATE TABLE defval_tbl (idx INTEGER, a INTEGER NULL DEFAULT 12)"};
  for (auto& create_sql : create_sqls) {
    sql("DROP TABLE IF EXISTS defval_tbl");
    sql(create_sql);
    sql("INSERT INTO defval_tbl(idx, a) VALUES (1, NULL)");
    sqlAndCompareResult("SELECT idx, a FROM defval_tbl", {{i(1), Null}});
  }
}

TEST_F(DefaultValuesTest, DefaultNotNull) {
  std::string create_table_query =
      "CREATE TABLE defval_tbl (idx INTEGER, a INTEGER NOT NULL DEFAULT 12)";
  sql(create_table_query);
  queryAndAssertException("INSERT INTO defval_tbl(idx, a) VALUES (1, NULL)",
                          "Cannot insert NULL into column a");
  sql("INSERT INTO defval_tbl(idx) VALUES (1)");
  sqlAndCompareResult("SELECT idx, a FROM defval_tbl", {{i(1), i(12)}});
}

TEST_F(DefaultValuesTest, NullDefault) {
  std::string create_table_query =
      "CREATE TABLE defval_tbl (idx INTEGER, a INTEGER DEFAULT NULL)";
  sql(create_table_query);
  sql("INSERT INTO defval_tbl(idx) VALUES (1)");
  sqlAndCompareResult("SELECT * FROM defval_tbl", {{i(1), Null}});
}

TEST_F(DefaultValuesTest, NotNullWithNullDefault) {
  queryAndAssertException(
      "CREATE TABLE defval_tbl (idx INTEGER, "
      "a INTEGER NOT NULL DEFAULT NULL)",
      "a: cannot set default value to NULL for NOT NULL column");
}

struct DefaultValueParams {
  DefaultValueParams(const SQLTypeInfo& t,
                     const std::string& v,
                     const std::string& e,
                     bool n,
                     const std::string& d)
      : type(t), value(v), error_message(e), is_null(n), description(d) {}

  SQLTypeInfo type;
  std::string value;
  std::string error_message;
  bool is_null;
  std::string description;

  friend std::ostream& operator<<(std::ostream& os, const DefaultValueParams& p) {
    return os << "Type: " << p.type.to_string() << ", Value: " << p.value
              << ", is_null: " << p.is_null;
  }
};

SQLTypeInfo decimal = SQLTypeInfo(SQLTypes::kDECIMAL, 4, 2, false);
SQLTypeInfo integer = SQLTypeInfo(SQLTypes::kINT);
SQLTypeInfo integer_notnull = SQLTypeInfo(SQLTypes::kINT, 0, 0, true);
SQLTypeInfo smallint = SQLTypeInfo(SQLTypes::kSMALLINT);
SQLTypeInfo timestamp = SQLTypeInfo(SQLTypes::kTIMESTAMP);
SQLTypeInfo date_in_days_16 =
    SQLTypeInfo(SQLTypes::kDATE, kENCODING_DATE_IN_DAYS, 16, SQLTypes::kNULLT);
SQLTypeInfo dict_encoded_text = SQLTypeInfo(SQLTypes::kTEXT, false, kENCODING_DICT);
SQLTypeInfo linestring_notnull = SQLTypeInfo(SQLTypes::kLINESTRING, 0, 0, true);
SQLTypeInfo text_array =
    SQLTypeInfo(SQLTypes::kARRAY, kENCODING_DICT, 32, SQLTypes::kTEXT);
SQLTypeInfo integer_array =
    SQLTypeInfo(SQLTypes::kARRAY, kENCODING_NONE, 0, SQLTypes::kINT);
auto fixed_integer_array = integer_array;
auto fixed_text_array = text_array;

class ValidateDefaultValuesTest : public testing::Test,
                                  public testing::WithParamInterface<DefaultValueParams> {
};

TEST_P(ValidateDefaultValuesTest, InvalidLiteralTest) {
  ColumnDescriptor cd(0, 1, "c", GetParam().type, 0);
  try {
    const std::string* value = GetParam().is_null ? nullptr : &GetParam().value;
    ddl_utils::validate_and_set_default_value(cd, value, GetParam().type.get_notnull());
    ASSERT_TRUE(false) << "Expected an error: " << GetParam().error_message;
  } catch (const std::exception& e) {
    ASSERT_EQ(e.what(), GetParam().error_message);
  }
}

INSTANTIATE_TEST_SUITE_P(
    ValidateDefaultValuesTest,
    ValidateDefaultValuesTest,
    testing::Values(
        DefaultValueParams(decimal,
                           "{1, 2, 3}",
                           "Invalid conversion from string to NUMERIC(0,0)",
                           false,
                           "ArrayAsDecimalValue"),
        DefaultValueParams(decimal,
                           "Hello",
                           "Invalid conversion from string to NUMERIC(0,0)",
                           false,
                           "TextAsDecimalValue"),
        DefaultValueParams(
            decimal,
            "123.4",
            "Decimal overflow: value is greater than 10^2 max 10000 value 12340",
            false,
            "DecimalOverflow"),
        DefaultValueParams(
            decimal,
            "123",
            "Decimal overflow: value is greater than 10^2 max 10000 value 12300",
            false,
            "DecimalOverflowNoDot"),
        DefaultValueParams(
            decimal,
            "-123.4",
            "Decimal overflow: value is less than -10^2 min -10000 value -12340",
            false,
            "DecimalUnderflow"),
        DefaultValueParams(integer,
                           "Hello",
                           "Unable to parse Hello to INTEGER",
                           false,
                           "TextAsIntegerValue"),
        DefaultValueParams(integer_notnull,
                           "Null",
                           "c: cannot set default value to NULL for NOT NULL column",
                           false,
                           "NullValueForNotNullInteger"),
        DefaultValueParams(smallint,
                           "999999999",
                           "Integer 999999999 is out of range for SMALLINT",
                           false,
                           "SmallintOverflow"),
        DefaultValueParams(smallint,
                           "-999999999",
                           "Integer -999999999 is out of range for SMALLINT",
                           false,
                           "SmallintUnderflow"),
        DefaultValueParams(dict_encoded_text,
                           std::string(StringDictionary::MAX_STRLEN + 1, 'a'),
                           "String too long for column c was 32768 max is 32767",
                           false,
                           "LongDictEncodedString"),
        DefaultValueParams(linestring_notnull,
                           "",
                           "c: cannot set default value to NULL for NOT NULL column",
                           false,
                           "EmptyNotNullGeo"),
        DefaultValueParams(linestring_notnull,
                           "Hello world",
                           "Unexpected geo literal 'Hello world' for column c: "
                           "GeoGeoFactory Error: unsupported geometry type",
                           false,
                           "HelloGeoString"),
        DefaultValueParams(linestring_notnull,
                           "LINESTRING(1)",
                           "Unexpected geo literal 'LINESTRING(1)' for column c: "
                           "GeoGeoFactory Error: corrupt input data",
                           false,
                           "MalformedGeoString"),
        DefaultValueParams(
            linestring_notnull,
            "POINT(1 -1)",
            "Geo literal 'POINT(1 -1)' doesn't match the type of column column c",
            false,
            "GeoTypeMismatch"),
        DefaultValueParams(integer_array,
                           "{1, 2, 3",
                           "c: arrays should start and end with curly braces",
                           false,
                           "ArrayWithoutClosingBrace"),
        DefaultValueParams(integer_array,
                           "{1, 2, 9999999999}",
                           "Integer 9999999999 is out of range for INTEGER",
                           false,
                           "IntegerArrayOverflow"),
        DefaultValueParams(integer_array,
                           "1, 2, 3",
                           "c: arrays should start and end with curly braces",
                           false,
                           "ArrayWithoutBraces"),
        DefaultValueParams(integer_array,
                           "ARRAY[1, 2]",
                           "c: arrays should start and end with curly braces",
                           false,
                           "UnsupportedArrayFormat"),
        DefaultValueParams(integer_array,
                           "12309834",
                           "c: arrays should start and end with curly braces",
                           false,
                           "LiteralInsteadOfIntArray"),
        DefaultValueParams(integer_array,
                           "{1, 2, Three}",
                           "Unable to parse Three to INTEGER",
                           false,
                           "TextInIntegerArray"),
        DefaultValueParams((fixed_integer_array.set_size(
                                fixed_integer_array.get_elem_type().get_size() * 4),
                            fixed_integer_array),
                           "{1, 2, 3}",
                           "Fixed length array column c expects 4 values, received 3",
                           false,
                           "NotEnoughElementsInFixedIntArray"),
        DefaultValueParams(timestamp,
                           "Hello",
                           "Invalid TIMESTAMP string (Hello)",
                           false,
                           "TextInsteadOfTimestamp"),
        DefaultValueParams(text_array,
                           "Hello",
                           "c: arrays should start and end with curly braces",
                           false,
                           "LiteralInsteadOfTextArray"),
        DefaultValueParams(
            (fixed_text_array.set_size(fixed_text_array.get_elem_type().get_size() * 4),
             fixed_text_array),
            "{a, b, c, d, e}",
            "Fixed length array column c expects 4 values, received 5",
            false,
            "TooManyElementsInFixedTextArray")),
    [](const auto& param_info) { return param_info.param.description; });

class CommentsBeforeCommandTest : public DBHandlerTestFixture {
 protected:
  inline static const std::string kCreateTableCommand{
      "CREATE TABLE test_table (i INTEGER);"};
};

TEST_F(CommentsBeforeCommandTest, SingleLineHyphenCommentBeforeCommand) {
  queryAndAssertException(
      " -- test comment\n" + kCreateTableCommand,
      "SQL statements starting with comments are currently not allowed.");
}

TEST_F(CommentsBeforeCommandTest, SingleLineSlashCommentBeforeCommand) {
  queryAndAssertException(
      "//test comment\n" + kCreateTableCommand,
      "SQL statements starting with comments are currently not allowed.");
}

TEST_F(CommentsBeforeCommandTest, MultiLineCommentBeforeCommand) {
  queryAndAssertException(
      "/* test comment 1\n test comment2*/" + kCreateTableCommand,
      "SQL statements starting with comments are currently not allowed.");
}

class TableOptionsValidationTest : public CreateAndDropTableDdlTest {
 protected:
  void TearDown() override {
    sql(getDropTableQuery(ddl_utils::TableType::TABLE, "test_table", true));
    CreateAndDropTableDdlTest::TearDown();
  }

  std::string getCreateTableQuery(
      const std::map<std::string, std::string>& options) const {
    return CreateAndDropTableDdlTest::getCreateTableQuery(
        ddl_utils::TableType::TABLE, "test_table", "(i INTEGER)", options);
  }
};

TEST_F(TableOptionsValidationTest, ReplicatedPartitionsNotSupported) {
  queryAndAssertException(getCreateTableQuery({{"partitions", "'REPLICATED'"}}),
                          "PARTITIONS='REPLICATED' is not supported");
}

class PageSizeValidationTest : public TableOptionsValidationTest {
 protected:
  std::string getCreateTableQuery(size_t page_size) const {
    return TableOptionsValidationTest::getCreateTableQuery(
        {{"page_size", std::to_string(page_size)}});
  }
};

TEST_F(PageSizeValidationTest, BelowMinPageSize) {
  const auto min_page_size = File_Namespace::FileBuffer::getMinPageSize();
  queryAndAssertException(
      PageSizeValidationTest::getCreateTableQuery(min_page_size - 1),
      "page_size cannot be less than " + std::to_string(min_page_size));
}

TEST_F(PageSizeValidationTest, MinPageSize) {
  sql(PageSizeValidationTest::getCreateTableQuery(
      File_Namespace::FileBuffer::getMinPageSize()));
  sql("INSERT INTO test_table VALUES (1);");
  sqlAndCompareResult("SELECT * FROM test_table;", {{i(1)}});
}

class StringTypeErrorValidationTest : public TableOptionsValidationTest,
                                      public testing::WithParamInterface<std::string> {};

TEST_P(StringTypeErrorValidationTest, StringOptions) {
  const auto& option_name = GetParam();
  queryAndAssertException(getCreateTableQuery({{option_name, "0"}}),
                          "The \"" + option_name + "\" option must be a string.");
}

INSTANTIATE_TEST_SUITE_P(
    OptionTypeValidation,
    StringTypeErrorValidationTest,
    ::testing::Values("partitions", "sort_column", "storage_type", "vacuum"));

class IntTypeErrorValidationTest : public TableOptionsValidationTest,
                                   public testing::WithParamInterface<std::string> {
 protected:
  std::string getCreateTableQuery(const std::map<std::string, std::string>& options,
                                  bool include_shard_key) const {
    return CreateAndDropTableDdlTest::getCreateTableQuery(
        ddl_utils::TableType::TABLE,
        "test_table",
        "(i INTEGER"s + (include_shard_key ? ", SHARD KEY (i)" : "") + ")",
        options);
  }
};

TEST_P(IntTypeErrorValidationTest, IntegerOptions) {
  const auto& option_name = GetParam();
  queryAndAssertException(
      getCreateTableQuery({{option_name, "'test'"}}, option_name == "shard_count"),
      to_upper(option_name) + " must be an integer literal.");
}

INSTANTIATE_TEST_SUITE_P(OptionTypeValidation,
                         IntTypeErrorValidationTest,
                         ::testing::Values("fragment_size",
                                           "max_chunk_size",
                                           "page_size",
                                           "max_rows",
                                           "shard_count",
                                           "max_rollback_epochs"));

class JoinShapeExecutionTest : public TableConstraintTest {
 protected:
  void SetUp() override {
    TableConstraintTest::SetUp();
    previous_rewrites_ = system_parameters_.enable_experimental_query_rewrites;
    sql("CREATE TABLE jr_foo (a INT, b INT, c INT);");
    sql("CREATE TABLE jr_bar (d INT, e INT, f INT);");
    sql("CREATE TABLE jr_baz (g INT, h INT);");
    sql("CREATE TABLE jr_qux (i INT, j INT);");
    sql("INSERT INTO jr_foo VALUES (1, 10, 1), (2, 20, 2), (3, 30, 3), (3, 31, NULL), "
        "(NULL, 40, 4), (5, 50, 5);");
    sql("INSERT INTO jr_bar VALUES (1, 100, 1), (2, 200, NULL), (3, 300, 3), "
        "(3, 301, 4), (NULL, 400, 5), (7, 700, 7);");
    sql("INSERT INTO jr_baz VALUES (1, 1), (3, 3), (7, 7), (NULL, 9);");
    sql("INSERT INTO jr_qux VALUES (1, 5), (3, 6), (3, 7), (NULL, 8), (9, 9);");
  }

  void TearDown() override {
    system_parameters_.enable_experimental_query_rewrites = previous_rewrites_;
    TableConstraintTest::TearDown();
  }

  std::string explain(const std::string& mode, const std::string& query) {
    TQueryResult result;
    sql(result, mode + " " + query);
    return result.row_set.columns.at(0).data.str_col.at(0);
  }

  // The rewritten plan must return the same rows as the unrewritten one.
  void expectSameResultWithAndWithoutRewrites(
      const std::string& query,
      const std::vector<std::vector<NullableTargetValue>>& expected) {
    for (bool enabled : {false, true}) {
      SCOPED_TRACE(enabled);
      system_parameters_.enable_experimental_query_rewrites = enabled;
      sqlAndCompareResult(query, expected);
    }
  }

  // For shapes the unrewritten plan does not execute correctly.
  void expectResultWithRewrites(
      const std::string& query,
      const std::vector<std::vector<NullableTargetValue>>& expected) {
    system_parameters_.enable_experimental_query_rewrites = true;
    sqlAndCompareResult(query, expected);
  }

 private:
  bool previous_rewrites_{};
};

TEST_F(JoinShapeExecutionTest, OrderedCrossProductKeepsWindowResults) {
  const std::string side =
      "(SELECT g, LAG(g) OVER (ORDER BY g) AS p FROM jr_baz WHERE g IS NOT NULL)";
  const std::string query = "SELECT /*+ allow_loop_join */ x.g,x.p,y.g,y.p FROM " + side +
                            " x, " + side + " y ORDER BY 1,3;";
  const ExpectedResult expected{{i(1), Null, i(1), Null},
                                {i(1), Null, i(3), i(1)},
                                {i(1), Null, i(7), i(3)},
                                {i(3), i(1), i(1), Null},
                                {i(3), i(1), i(3), i(1)},
                                {i(3), i(1), i(7), i(3)},
                                {i(7), i(3), i(1), Null},
                                {i(7), i(3), i(3), i(1)},
                                {i(7), i(3), i(7), i(3)}};
  expectSameResultWithAndWithoutRewrites(query, expected);
}

TEST_F(JoinShapeExecutionTest, OrderedValuesJoinKeepsNamedWindowResults) {
  const std::string side =
      "(SELECT i, LAG(i) OVER named_window FROM (VALUES (1), (2), (3)) AS t (i) "
      "WINDOW named_window AS (ORDER BY i))";
  const std::string query =
      "SELECT * FROM " + side + " t1, " + side + " t2 ORDER BY 1,2,3,4;";
  const ExpectedResult expected{{i(1), Null, i(1), Null},
                                {i(1), Null, i(2), i(1)},
                                {i(1), Null, i(3), i(2)},
                                {i(2), i(1), i(1), Null},
                                {i(2), i(1), i(2), i(1)},
                                {i(2), i(1), i(3), i(2)},
                                {i(3), i(2), i(1), Null},
                                {i(3), i(2), i(2), i(1)},
                                {i(3), i(2), i(3), i(2)}};
  expectSameResultWithAndWithoutRewrites(query, expected);
}

TEST_F(JoinShapeExecutionTest, InnerJoinKeepsOrAcrossInputs) {
  const std::string query =
      "SELECT b, e FROM jr_foo JOIN jr_bar ON a = d AND (b > 10 OR e > 200) ORDER BY "
      "b, e";
  const ExpectedResult expected{{i(20), i(200)},
                                {i(30), i(300)},
                                {i(30), i(301)},
                                {i(31), i(300)},
                                {i(31), i(301)}};
  expectSameResultWithAndWithoutRewrites(query, expected);
}

TEST_F(JoinShapeExecutionTest, InnerJoinDerivesDomainFiltersFromDisjunction) {
  const std::string query =
      "SELECT b, e FROM jr_foo JOIN jr_bar ON a = d WHERE (a = 1 AND e = 100) OR (a = "
      "3 AND e = 300) ORDER BY b, e";
  const ExpectedResult expected{{i(10), i(100)}, {i(30), i(300)}, {i(31), i(300)}};
  expectSameResultWithAndWithoutRewrites(query, expected);
}

TEST_F(JoinShapeExecutionTest, LeftJoinKeepsRightOnlyConditions) {
  const std::string query =
      "SELECT b, e FROM jr_foo LEFT JOIN jr_bar ON a = d AND e > 100 ORDER BY b, e";
  const ExpectedResult expected{{i(10), Null},
                                {i(20), i(200)},
                                {i(30), i(300)},
                                {i(30), i(301)},
                                {i(31), i(300)},
                                {i(31), i(301)},
                                {i(40), Null},
                                {i(50), Null}};
  expectSameResultWithAndWithoutRewrites(query, expected);
}

TEST_F(JoinShapeExecutionTest, LeftJoinKeepsLeftOnlyConditions) {
  const std::string query =
      "SELECT b, e FROM jr_foo LEFT JOIN jr_bar ON a = d AND b > 20 ORDER BY b, e";
  const ExpectedResult expected{{i(10), Null},
                                {i(20), Null},
                                {i(30), i(300)},
                                {i(30), i(301)},
                                {i(31), i(300)},
                                {i(31), i(301)},
                                {i(40), Null},
                                {i(50), Null}};
  expectSameResultWithAndWithoutRewrites(query, expected);
}

TEST_F(JoinShapeExecutionTest, LeftJoinMixesLeftOnlyAndRightOnlyConditions) {
  const std::string query =
      "SELECT b, e, f FROM jr_foo LEFT JOIN jr_bar ON a = d AND e >= 100 AND b > 10 AND "
      "c = f ORDER BY b, e";
  const ExpectedResult expected{{i(10), Null, Null},
                                {i(20), Null, Null},
                                {i(30), i(300), i(3)},
                                {i(31), Null, Null},
                                {i(40), Null, Null},
                                {i(50), Null, Null}};
  expectSameResultWithAndWithoutRewrites(query, expected);
}

TEST_F(JoinShapeExecutionTest, ConnectedJoinChain) {
  const std::string query =
      "SELECT b, e, h, j FROM jr_foo, jr_bar, jr_baz, jr_qux WHERE a = d AND d = g "
      "AND g = i ORDER BY b, e, h, j";
  const ExpectedResult expected{{i(10), i(100), i(1), i(5)},
                                {i(30), i(300), i(3), i(6)},
                                {i(30), i(300), i(3), i(7)},
                                {i(30), i(301), i(3), i(6)},
                                {i(30), i(301), i(3), i(7)},
                                {i(31), i(300), i(3), i(6)},
                                {i(31), i(300), i(3), i(7)},
                                {i(31), i(301), i(3), i(6)},
                                {i(31), i(301), i(3), i(7)}};
  expectSameResultWithAndWithoutRewrites(query, expected);
}

TEST_F(JoinShapeExecutionTest, ConnectedJoinStarWithFilters) {
  const std::string query =
      "SELECT b, e, h, j FROM jr_foo, jr_bar, jr_baz, jr_qux WHERE a = d AND a = g "
      "AND a = i AND e > 100 AND j > 5 ORDER BY b, e, h, j";
  const ExpectedResult expected{{i(30), i(300), i(3), i(6)},
                                {i(30), i(300), i(3), i(7)},
                                {i(30), i(301), i(3), i(6)},
                                {i(30), i(301), i(3), i(7)},
                                {i(31), i(300), i(3), i(6)},
                                {i(31), i(300), i(3), i(7)},
                                {i(31), i(301), i(3), i(6)},
                                {i(31), i(301), i(3), i(7)}};
  expectSameResultWithAndWithoutRewrites(query, expected);
}

TEST_F(JoinShapeExecutionTest, DimensionTextFiltersPreserveStarRows) {
  const auto trust = system_parameters_.trust_unenforced_table_constraints;
  ScopeGuard restore = [&] {
    system_parameters_.trust_unenforced_table_constraints = trust;
  };
  system_parameters_.trust_unenforced_table_constraints = true;
  sql("CREATE TABLE jf_a (k INT NOT NULL, label TEXT NOT NULL ENCODING DICT(8),"
      " PRIMARY KEY(k));");
  sql("CREATE TABLE jf_b (j INT NOT NULL, region TEXT NOT NULL ENCODING DICT(8),"
      " PRIMARY KEY(j));");
  sql("CREATE TABLE jf_f (x INT NOT NULL, y INT NOT NULL, n INT NOT NULL,"
      " FOREIGN KEY(x) REFERENCES jf_a(k), FOREIGN KEY(y) REFERENCES jf_b(j));");
  sql("INSERT INTO jf_a VALUES (1,'gamma'),(2,'alpha'),(3,'beta');");
  sql("INSERT INTO jf_b VALUES (11,'east'),(12,'west');");
  sql("INSERT INTO jf_f VALUES (2,11,10),(2,11,11),(2,12,12),(1,11,13),(3,11,14);");
  const std::string join = "SELECT n FROM jf_f JOIN jf_a ON k=x JOIN jf_b ON y=j WHERE ";
  const std::string tail = " AND region='east' ORDER BY n";
  const ExpectedResult expected{{i(10)}, {i(11)}, {i(14)}};
  const auto list = join + "label IN ('alpha','beta')" + tail;
  expectSameResultWithAndWithoutRewrites(list, expected);
  // Check relative placement, independent of join order and SEARCH vs OR.
  for (bool enabled : {false, true}) {
    system_parameters_.enable_experimental_query_rewrites = enabled;
    const auto plan = explain("EXPLAIN CALCITE", list);
    const auto join_pos = plan.find("LogicalJoin");
    ASSERT_NE(join_pos, std::string::npos) << plan;
    ASSERT_NE(plan.find("'alpha'"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("'alpha'") > join_pos, enabled) << plan;
    EXPECT_LT(plan.find("'east'"), join_pos) << plan;
  }
  expectSameResultWithAndWithoutRewrites(
      "SELECT COUNT(*),SUM(n) FROM jf_f JOIN jf_a ON k=x "
      "WHERE label IN ('alpha','beta')",
      {{i(4), i(47)}});
  expectSameResultWithAndWithoutRewrites(
      "SELECT COUNT(*),SUM(n) FROM jf_f JOIN jf_a ON k=x JOIN jf_b ON y=j "
      "WHERE label IN ('alpha','beta') AND region IN ('east','north')",
      {{i(3), i(35)}});
  expectSameResultWithAndWithoutRewrites(join + "label BETWEEN 'alpha' AND 'beta'" + tail,
                                         expected);
  expectSameResultWithAndWithoutRewrites(join + "label='alpha'" + tail,
                                         {{i(10)}, {i(11)}});
  expectSameResultWithAndWithoutRewrites(
      "SELECT n FROM jf_f CROSS JOIN jf_a JOIN jf_b ON x=k AND y=j "
      "WHERE label IN ('alpha','beta')" +
          tail,
      expected);
}

TEST_F(JoinShapeExecutionTest, MixedDimensionFiltersUseScanFallback) {
  const auto trust = system_parameters_.trust_unenforced_table_constraints;
  ScopeGuard restore = [&] {
    system_parameters_.trust_unenforced_table_constraints = trust;
  };
  system_parameters_.trust_unenforced_table_constraints = true;
  // INT keys cannot use the stored FIXED(32) BIGINT prefilter.
  sql("CREATE TABLE jm_a (a INT NOT NULL, label TEXT NOT NULL ENCODING DICT(8),"
      " PRIMARY KEY(a));");
  sql("CREATE TABLE jm_b (b INT NOT NULL, region TEXT NOT NULL ENCODING DICT(8),"
      " PRIMARY KEY(b));");
  sql("CREATE TABLE jm_c (c INT NOT NULL, yr INT, PRIMARY KEY(c));");
  sql("CREATE TABLE jm_f (x INT NOT NULL, y INT NOT NULL, z INT NOT NULL, n INT,"
      " FOREIGN KEY(x) REFERENCES jm_a(a), FOREIGN KEY(y) REFERENCES jm_b(b),"
      " FOREIGN KEY(z) REFERENCES jm_c(c));");
  sql("INSERT INTO jm_a VALUES (1,'alpha'),(2,'beta');");
  sql("INSERT INTO jm_b VALUES (8,'east'),(9,'west');");
  sql("INSERT INTO jm_c VALUES (50,2000),(51,2001),(52,2002),(53,NULL);");
  sql("INSERT INTO jm_f VALUES (1,8,50,10),(1,8,51,11),(1,8,52,12),(1,9,51,13),"
      "(2,8,51,14),(1,8,50,15),(1,8,53,16);");
  const std::string base =
      "SELECT n FROM jm_f JOIN jm_a ON a=x JOIN jm_b ON y=b JOIN jm_c ON c=z "
      "WHERE region='east' AND label='alpha'";
  const auto mixed = base + " AND yr BETWEEN 2000 AND 2001 ORDER BY n";
  const auto simple = base + " ORDER BY n";
  const ExpectedResult expected{{i(10)}, {i(11)}, {i(15)}};
  expectSameResultWithAndWithoutRewrites(mixed, expected);
  expectSameResultWithAndWithoutRewrites(base + " AND yr IN (2000,2001) ORDER BY n",
                                         expected);
  expectSameResultWithAndWithoutRewrites(simple,
                                         {{i(10)}, {i(11)}, {i(12)}, {i(15)}, {i(16)}});
  for (bool enabled : {false, true}) {
    system_parameters_.enable_experimental_query_rewrites = enabled;
    for (const auto& query : {simple, mixed}) {
      const auto plan = explain("EXPLAIN CALCITE", query);
      const auto join = plan.find("LogicalJoin");
      ASSERT_NE(join, std::string::npos) << plan;
      for (const auto* value : {"'alpha'", "'east'"}) {
        const auto pos = plan.find(value);
        ASSERT_NE(pos, std::string::npos) << plan;
        EXPECT_EQ(pos > join, enabled && query == mixed) << plan;
      }
    }
  }
}

TEST_F(JoinShapeExecutionTest, DimensionFiltersChooseWholeScans) {
  const auto trust = system_parameters_.trust_unenforced_table_constraints;
  ScopeGuard restore = [&] {
    system_parameters_.trust_unenforced_table_constraints = trust;
  };
  system_parameters_.trust_unenforced_table_constraints = true;
  sql("CREATE TABLE jp_a (a BIGINT NOT NULL ENCODING FIXED(32),"
      " label TEXT NOT NULL ENCODING DICT(8), category TEXT, PRIMARY KEY(a));");
  sql("CREATE TABLE jp_b (b INT NOT NULL, region TEXT, PRIMARY KEY(b));");
  sql("CREATE TABLE jp_c (c INT NOT NULL, city TEXT, active BOOLEAN, PRIMARY KEY(c));");
  sql("CREATE TABLE jp_f (x BIGINT NOT NULL ENCODING FIXED(32), y INT NOT NULL,"
      " z INT NOT NULL, n INT, FOREIGN KEY(x) REFERENCES jp_a(a),"
      " FOREIGN KEY(y) REFERENCES jp_b(b), FOREIGN KEY(z) REFERENCES jp_c(c));");
  sql("INSERT INTO jp_a VALUES (1,'alpha','red'),(2,'beta','red'),(3,'alpha','tan');");
  sql("INSERT INTO jp_b VALUES (8,'east'),(9,'west');");
  sql("INSERT INTO jp_c VALUES (50,'Paris',true),(51,'Lyon',false);");
  sql("INSERT INTO jp_f VALUES (1,8,50,10),(2,8,50,11),(3,8,50,12),"
      "(1,9,50,13),(1,8,51,14);");
  // The list already materializes jp_a. Keep both of its filters together.
  // jp_c cannot materialize here, leaving just one extra equality on jp_b.
  const std::string query =
      "SELECT n FROM jp_f JOIN jp_a ON a=x JOIN jp_b ON y=b JOIN jp_c ON c=z "
      "WHERE region='east' AND city='Paris' AND label='alpha' "
      "AND category IN ('red','blue') ORDER BY n";
  expectSameResultWithAndWithoutRewrites(query, {{i(10)}});
  for (bool enabled : {false, true}) {
    system_parameters_.enable_experimental_query_rewrites = enabled;
    const auto plan = explain("EXPLAIN CALCITE", query);
    const auto join = plan.find("LogicalJoin");
    ASSERT_NE(join, std::string::npos) << plan;
    for (const auto* value : {"'red'", "'alpha'"}) {
      const auto pos = plan.find(value);
      ASSERT_NE(pos, std::string::npos) << plan;
      EXPECT_EQ(pos > join, enabled) << plan;
    }
    EXPECT_LT(plan.find("'east'"), join) << plan;
    EXPECT_LT(plan.find("'Paris'"), join) << plan;
  }
}

TEST_F(JoinShapeExecutionTest, ConnectedJoinWithAggregateFactors) {
  const std::string query =
      "SELECT a, m, c2 FROM jr_foo, (SELECT d, MAX(e) AS m FROM jr_bar GROUP BY d) t, "
      "(SELECT g, COUNT(*) AS c2 FROM jr_baz GROUP BY g) u WHERE a = d AND d = g "
      "ORDER BY a";
  const ExpectedResult expected{
      {i(1), i(100), i(1)}, {i(3), i(301), i(1)}, {i(3), i(301), i(1)}};
  expectSameResultWithAndWithoutRewrites(query, expected);
}

TEST_F(JoinShapeExecutionTest, ConnectedJoinSelfJoins) {
  const std::string query =
      "SELECT x.b, y.b, z.b FROM jr_foo x, jr_foo y, jr_foo z WHERE x.a = y.c AND y.a "
      "= z.c ORDER BY x.b, y.b, z.b";
  const ExpectedResult expected{{i(10), i(10), i(10)},
                                {i(20), i(20), i(20)},
                                {i(30), i(30), i(30)},
                                {i(31), i(30), i(30)},
                                {i(50), i(50), i(50)}};
  expectSameResultWithAndWithoutRewrites(query, expected);
}

TEST_F(JoinShapeExecutionTest, NestedJoinSyntax) {
  const std::string query =
      "SELECT b, e, h, j FROM jr_foo JOIN (jr_bar JOIN jr_baz ON d = g) ON a = d JOIN "
      "jr_qux ON a = i ORDER BY b, e, h, j";
  const ExpectedResult expected{{i(10), i(100), i(1), i(5)},
                                {i(30), i(300), i(3), i(6)},
                                {i(30), i(300), i(3), i(7)},
                                {i(30), i(301), i(3), i(6)},
                                {i(30), i(301), i(3), i(7)},
                                {i(31), i(300), i(3), i(6)},
                                {i(31), i(300), i(3), i(7)},
                                {i(31), i(301), i(3), i(6)},
                                {i(31), i(301), i(3), i(7)}};
  expectResultWithRewrites(query, expected);
}

TEST_F(JoinShapeExecutionTest, EmptyBuildKeepsPreservedGroups) {
  expectSameResultWithAndWithoutRewrites(
      "SELECT a, COUNT(e) FROM jr_foo LEFT JOIN jr_bar ON a=d AND e>900 "
      "WHERE a IS NOT NULL GROUP BY a ORDER BY a;",
      {{i(1), i(0)}, {i(2), i(0)}, {i(3), i(0)}, {i(5), i(0)}});
  expectSameResultWithAndWithoutRewrites(
      "SELECT n, COUNT(*) FROM (SELECT a, COUNT(e) AS n FROM jr_foo "
      "LEFT JOIN jr_bar ON a=d AND e>900 WHERE a IS NOT NULL GROUP BY a) t "
      "GROUP BY n;",
      {{i(0), i(4)}});
}

TEST_F(JoinShapeExecutionTest, GroupedLeftJoinWithEmptyDerivedInput) {
  sql("CREATE TABLE jr_d (k INT);");
  sql("CREATE TABLE jr_f (dk INT, a INT);");
  sql("INSERT INTO jr_d VALUES (1),(2);");
  sql("INSERT INTO jr_f VALUES (1,3);");
  const std::string groups =
      "SELECT d.k, COUNT(f.a) AS n FROM jr_d d LEFT JOIN "
      "(SELECT * FROM jr_f WHERE a > 6) f ON f.dk=d.k GROUP BY d.k";
  expectSameResultWithAndWithoutRewrites(groups + " ORDER BY d.k;",
                                         {{i(1), i(0)}, {i(2), i(0)}});
  expectSameResultWithAndWithoutRewrites(
      "SELECT n, COUNT(*) FROM (" + groups + ") g GROUP BY n;", {{i(0), i(2)}});

  sql("INSERT INTO jr_f VALUES (1,7),(1,8);");
  expectSameResultWithAndWithoutRewrites(groups + " ORDER BY d.k;",
                                         {{i(1), i(2)}, {i(2), i(0)}});
}

TEST_F(JoinShapeExecutionTest, CalciteRespectsExplicitJoinOrder) {
  const std::string query =
      "SELECT /*+ table_reordering_off */ d.b FROM jr_baz c "
      "JOIN jr_bar f ON f.f=c.g JOIN jr_foo d ON f.d=d.a AND d.a=c.g "
      "ORDER BY d.b";
  for (bool enabled : {false, true}) {
    system_parameters_.enable_experimental_query_rewrites = enabled;
    auto plan = explain("EXPLAIN CALCITE", query);
    const auto first = plan.find("jr_baz");
    const auto second = plan.find("jr_bar");
    const auto third = plan.find("jr_foo");
    ASSERT_NE(std::string::npos, third) << plan;
    EXPECT_LT(first, second) << plan;
    EXPECT_LT(second, third) << plan;
    sqlAndCompareResult(query, {{i(10)}, {i(30)}, {i(31)}});
  }
}

TEST_F(JoinShapeExecutionTest, NullRejectedJoinRetainsPhysicalPayloadTypes) {
  sql("CREATE TABLE jr_typed (k INT NOT NULL, g POINT NOT NULL, a INT[] NOT NULL, "
      "s TEXT NOT NULL);");
  sql("INSERT INTO jr_typed VALUES (1, 'POINT (1 2)', ARRAY[7], 'abc');");
  const std::string query =
      "SELECT ST_X(t.g), t.a[1], t.s FROM jr_foo d LEFT JOIN jr_typed t ON d.a=t.k "
      "WHERE t.k>0;";
  for (bool enabled : {false, true}) {
    system_parameters_.enable_experimental_query_rewrites = enabled;
    const auto plan = explain("EXPLAIN CALCITE", query);
    ASSERT_EQ(std::string::npos, plan.find("):GEOMETRY")) << plan;
    ASSERT_EQ(std::string::npos, plan.find("):INTEGER ARRAY")) << plan;
    sqlAndCompareResult(query, {{1.0, i(7), "abc"}});
  }
}

TEST_F(JoinShapeExecutionTest, NestedFullJoinFiltersUseParentOrdinals) {
  const ExpectedResult rows{{i(1), i(1), i(1)},
                            {i(3), i(3), i(3)},
                            {i(3), i(3), i(3)},
                            {i(3), i(3), i(3)},
                            {i(3), i(3), i(3)}};
  for (const std::string from : {"(jr_foo FULL JOIN jr_bar ON a=d) JOIN jr_baz ON d=g",
                                 "jr_baz JOIN (jr_foo FULL JOIN jr_bar ON a=d) ON d=g"}) {
    expectSameResultWithAndWithoutRewrites(
        "SELECT a,d,g FROM " + from +
            " WHERE a IS NOT NULL AND d IS NOT NULL ORDER BY a,d,g;",
        rows);
  }
}

TEST_F(JoinShapeExecutionTest, PreservedFilterAndPartialCrossProduct) {
  expectSameResultWithAndWithoutRewrites(
      "SELECT COUNT(*) FROM jr_foo LEFT JOIN jr_bar ON a=d WHERE b>40;", {{i(1)}});
  expectResultWithRewrites(
      "SELECT /*+ allow_loop_join */ COUNT(*) FROM jr_baz x, jr_baz y, jr_baz z "
      "WHERE x.g=y.g AND z.h=1;",
      {{i(3)}});
  expectSameResultWithAndWithoutRewrites(
      "SELECT /*+ allow_loop_join */ a,b FROM (SELECT SUM(g) AS a FROM jr_baz) x, "
      "(SELECT MAX(j) AS b FROM jr_qux) y;",
      {{i(11), i(9)}});
}
TEST_F(JoinShapeExecutionTest, JoinPredicatesRunInOneStep) {
  const std::string left =
      "SELECT COUNT(*) FROM jr_foo LEFT JOIN jr_bar ON a=d WHERE b>40;";
  const std::string inner =
      "SELECT b FROM jr_foo, jr_bar WHERE a=d AND f IS NOT NULL AND b>30;";
  for (bool enabled : {false, true}) {
    SCOPED_TRACE(enabled);
    system_parameters_.enable_experimental_query_rewrites = enabled;
    for (const auto& query : {left, inner}) {
      const auto plan = explain("EXPLAIN PLAN", query);
      // RelAlgDagViewer only prints the step column for multi-step plans.
      EXPECT_NE(std::string::npos, plan.find("RelLeftDeepInnerJoin")) << plan;
      EXPECT_EQ(std::string::npos, plan.find("STEP ")) << plan;
    }
    EXPECT_NE(std::string::npos,
              explain("EXPLAIN", left).find("hoisted_left_join_filters_"));
    sqlAndCompareResult(left, {{i(1)}});
    sqlAndCompareResult(inner, {{i(31)}, {i(31)}});
  }
}

TEST_F(JoinShapeExecutionTest, GeoPayloadStaysOnScan) {
  sql("CREATE TABLE jr_geo (k INT, v INT, p GEOMETRY(POLYGON, 4326));");
  sql("INSERT INTO jr_geo VALUES (1, 10, 'POLYGON((0 0,4 0,4 4,0 0))'), "
      "(1, 20, 'POLYGON((0 0,4 0,4 4,0 0))');");
  const std::string query = "SELECT v,p FROM jr_geo, jr_baz WHERE k=g AND v<20;";
  std::string expected_polygon;
  for (bool enabled : {false, true}) {
    system_parameters_.enable_experimental_query_rewrites = enabled;
    TQueryResult result;
    sql(result, query);
    ASSERT_EQ(std::vector<int64_t>{10}, result.row_set.columns.at(0).data.int_col);
    const auto& polygons = result.row_set.columns.at(1).data.str_col;
    ASSERT_EQ(size_t(1), polygons.size());
    EXPECT_EQ(size_t(0), polygons.front().find("POLYGON"));
    if (enabled) {
      EXPECT_EQ(expected_polygon, polygons.front());
    } else {
      expected_polygon = polygons.front();
    }
  }
}

TEST_F(JoinShapeExecutionTest, MixedAndDisconnectedJoinGraphs) {
  expectSameResultWithAndWithoutRewrites(
      "SELECT COUNT(*) FROM jr_foo LEFT JOIN jr_bar ON a=d "
      "LEFT JOIN jr_baz ON d=g WHERE h=1;",
      {{i(1)}});
  expectSameResultWithAndWithoutRewrites(
      "SELECT COUNT(*) FROM jr_foo LEFT JOIN jr_bar ON a=d "
      "JOIN jr_baz ON d=g;",
      {{i(5)}});
  expectSameResultWithAndWithoutRewrites(
      "SELECT /*+ allow_loop_join */ COUNT(*) FROM jr_foo,jr_bar,jr_baz,jr_qux "
      "WHERE a=d AND g=i;",
      {{i(18)}});
  expectSameResultWithAndWithoutRewrites(
      "SELECT /*+ allow_loop_join */ COUNT(*) FROM jr_baz,jr_foo,jr_bar,jr_qux "
      "WHERE a=d AND e IS NULL;",
      {{i(0)}});
  expectSameResultWithAndWithoutRewrites(
      "SELECT /*+ allow_loop_join */ COUNT(*) FROM jr_baz x,jr_baz y,jr_baz z;",
      {{i(64)}});
  expectSameResultWithAndWithoutRewrites(
      "SELECT /*+ allow_loop_join */ COUNT(*) FROM jr_baz u,jr_baz v,jr_baz w,jr_baz x "
      "WHERE u.g=v.g AND u.g=3 AND v.g=3 AND w.g=x.g AND u.h=w.g;",
      {{i(1)}});
  expectSameResultWithAndWithoutRewrites(
      "SELECT COUNT(*) FROM jr_baz a,jr_baz b,jr_baz c,jr_baz d,jr_baz e,jr_baz f "
      "WHERE a.g=b.g AND b.g=c.g AND c.g=d.g AND d.g=e.g AND e.g=f.g AND f.h>1;",
      {{i(2)}});
}

TEST_F(JoinShapeExecutionTest, SortKeepsWindowCrossProductProjection) {
  const std::string side =
      "(SELECT g, LAG(g) OVER (ORDER BY g) AS p FROM jr_baz WHERE g IS NOT NULL)";
  const std::string query = "SELECT /*+ allow_loop_join */ x.g,x.p,y.g,y.p FROM " + side +
                            " x, " + side + " y ORDER BY 1,3;";
  for (bool enabled : {false, true}) {
    system_parameters_.enable_experimental_query_rewrites = enabled;
    const auto plan = explain("EXPLAIN CALCITE", query);
    ASSERT_NE(std::string::npos, plan.find("LogicalSort")) << plan;
    ASSERT_NE(std::string::npos, plan.find("\n  LogicalProject")) << plan;
  }
}

TEST_F(JoinShapeExecutionTest, CountMembershipPreservesDuplicateProbeRows) {
  const std::string query =
      "SELECT COUNT(*) FROM jr_foo WHERE a IN "
      "(SELECT k FROM (SELECT d AS k FROM jr_bar WHERE e<302) t)";
  // A zero-column Project cannot supply a native input to the scalar count.
  system_parameters_.enable_experimental_query_rewrites = true;
  const auto plan = explain("EXPLAIN CALCITE", query + ";");
  ASSERT_EQ(std::string::npos, plan.find("LogicalProject\n")) << plan;
  // Both sides contain key 3 twice. Count both probe rows, once each.
  expectSameResultWithAndWithoutRewrites(query + ";", {{i(4)}});
  expectSameResultWithAndWithoutRewrites(query + " AND b>10;", {{i(3)}});
}

TEST_F(JoinShapeExecutionTest, GroupedCorrelatedViewsRetainBothGroupKeys) {
  const std::string query =
      "WITH keys AS (SELECT a FROM jr_foo), "
      "v AS (SELECT (SELECT MAX(a) FROM keys WHERE a < x.a) AS k "
      "FROM jr_foo x JOIN jr_bar y ON x.a=y.d WHERE y.e=-8), "
      "w AS (SELECT (SELECT MAX(a) FROM keys WHERE a < x.a) AS k "
      "FROM jr_foo x JOIN jr_bar y ON x.a=y.d WHERE y.e=-9) "
      "SELECT v.k,w.k,COUNT(*) FROM v LEFT JOIN w ON v.k=w.k "
      "WHERE w.k IS NULL GROUP BY 1,2;";
  for (bool enabled : {false, true}) {
    system_parameters_.enable_experimental_query_rewrites = enabled;
    const auto plan = explain("EXPLAIN CALCITE", query);
    ASSERT_NE(std::string::npos, plan.find("group=[{0, 1}]")) << plan;
    ASSERT_NE(std::string::npos, plan.find("LogicalProject(k=[$0], k0=[$1])")) << plan;
    ASSERT_NE(std::string::npos, plan.find("joinType=[left]")) << plan;
    sqlAndCompareResult(query, {});
  }
}

TEST_F(JoinShapeExecutionTest, GroupedLeftJoinKeepsUnmatchedGroupKey) {
  sql("CREATE TABLE jr_left_key (x INT);");
  sql("CREATE TABLE jr_right_key (x INT);");
  sql("INSERT INTO jr_left_key VALUES (1), (2);");
  sql("INSERT INTO jr_right_key VALUES (1);");
  const std::string query =
      "SELECT v.g, w.g, COUNT(*) FROM "
      "(SELECT MAX(x) AS g FROM jr_left_key GROUP BY x) v LEFT JOIN "
      "(SELECT MAX(x) AS g FROM jr_right_key GROUP BY x) w ON v.g=w.g "
      "WHERE w.g IS NULL GROUP BY 1,2;";
  for (bool enabled : {false, true}) {
    SCOPED_TRACE(enabled);
    system_parameters_.enable_experimental_query_rewrites = enabled;
    ASSERT_FALSE(explain("EXPLAIN PLAN", query).empty());
    sqlAndCompareResult(query, {{i(2), Null, i(1)}});
  }
}

TEST_F(JoinShapeExecutionTest, GroupedMembershipPreservesProbeRowsAcrossJoins) {
  sql("CREATE TABLE jr_membership_probe (k INT NOT NULL);");
  sql("INSERT INTO jr_membership_probe VALUES (1), (3), (3), (5);");
  sql("CREATE TABLE jr_membership_build (k INT NOT NULL, active INT NOT NULL);");
  sql("INSERT INTO jr_membership_build VALUES (1, 100), (3, 300), (7, 700);");
  ScopeGuard restore = [recycler = g_enable_data_recycler,
                        hash = g_use_hashtable_cache,
                        results = g_use_query_resultset_cache] {
    g_enable_data_recycler = recycler;
    g_use_hashtable_cache = hash;
    g_use_query_resultset_cache = results;
  };
  g_enable_data_recycler = true;
  g_use_query_resultset_cache = false;
  for (const bool hash : {false, true}) {
    SCOPED_TRACE(hash);
    g_use_hashtable_cache = hash;
    for (const bool rewrites : {false, true}) {
      SCOPED_TRACE(rewrites);
      system_parameters_.enable_experimental_query_rewrites = rewrites;
      const std::string grouped =
          "SELECT p.k, COUNT(*) FROM jr_membership_probe p JOIN jr_baz ON p.k=g "
          "WHERE p.k NOT IN (SELECT k FROM jr_membership_build WHERE active > ";
      const std::string suffix = ") GROUP BY p.k ORDER BY p.k;";
      if (rewrites) {
        const auto plan = explain("EXPLAIN CALCITE", grouped + "0" + suffix);
        ASSERT_NE(plan.find("joinType=[anti]"), std::string::npos) << plan;
      }
      sqlAndCompareResult(grouped + "0" + suffix, {});
      sqlAndCompareResult(grouped + "500" + suffix, {{i(1), i(1)}, {i(3), i(2)}});
      sqlAndCompareResult(
          "SELECT DISTINCT b FROM jr_foo JOIN jr_bar ON a=d WHERE e=301 ORDER BY b;",
          {{i(30)}, {i(31)}});
      sqlAndCompareResult(grouped + "0" + suffix, {});
    }
  }
}

class JoinCacheHistoryTest : public TableConstraintTest,
                             public ::testing::WithParamInterface<bool> {
 protected:
  void createFilteredGroupTables();
  static const std::array<std::string, 9> filteredGroupQueries;
  [[nodiscard]] ScopeGuard configureSession() {
    ScopeGuard restore = [this,
                          mode = getExecuteMode(),
                          rewrites =
                              system_parameters_.enable_experimental_query_rewrites,
                          recycler = g_enable_data_recycler,
                          hash = g_use_hashtable_cache,
                          results = g_use_query_resultset_cache] {
      setExecuteMode(mode);
      system_parameters_.enable_experimental_query_rewrites = rewrites;
      g_enable_data_recycler = recycler;
      g_use_hashtable_cache = hash;
      g_use_query_resultset_cache = results;
    };
    EXPECT_TRUE(setExecuteMode(TExecuteMode::CPU));
    system_parameters_.enable_experimental_query_rewrites = true;
    g_enable_data_recycler = true;
    g_use_hashtable_cache = GetParam();
    g_use_query_resultset_cache = false;
    return restore;
  }
};

TEST_P(JoinCacheHistoryTest, DistinctJoinAfterGroupedExistsAndNotIn) {
  const auto restore = configureSession();

  sql("CREATE TABLE d (k1 INTEGER NOT NULL, k2 INTEGER NOT NULL, "
      "name TEXT ENCODING DICT(32), dv DOUBLE, CONSTRAINT d_pk PRIMARY KEY (k1, k2));");
  sql("CREATE TABLE f (id INTEGER NOT NULL, d_k1 INTEGER NOT NULL, "
      "d_k2 INTEGER NOT NULL, a INTEGER, b INTEGER, v INTEGER);");
  sql("CREATE TABLE g (d2_k INTEGER NOT NULL);");
  sql("INSERT INTO d VALUES (3, 4, 'b', NULL);");
  sql("INSERT INTO f VALUES (7, 4, 4, 6, 6, 4), (8, 1, 4, 1, 6, NULL);");
  sql("INSERT INTO g VALUES (5), (3);");

  // Keep these statements in one session, without clearing caches between them.
  sqlAndCompareResult(
      "SELECT d.name, COUNT(*) FROM f l1 JOIN d ON l1.d_k1 = d.k1 AND l1.d_k2 = d.k2 "
      "WHERE EXISTS (SELECT 1 FROM f l2 WHERE l2.v = l1.v AND l2.b <> l1.b) "
      "AND NOT EXISTS (SELECT 1 FROM f l3 WHERE l3.v = l1.v AND l3.b <> l1.b "
      "AND l3.v > 1) GROUP BY d.name;",
      {});
  TQueryResult middle;
  sql(middle, "SELECT o.d2_k FROM g o WHERE o.d2_k NOT IN (SELECT i.d_k2 FROM f i);");
  ASSERT_EQ(middle.row_set.columns.size(), size_t(1));
  const auto& column = middle.row_set.columns.front();
  EXPECT_EQ(column.nulls, (std::vector<bool>{false, false}));
  auto ids = column.data.int_col;
  std::sort(ids.begin(), ids.end());
  EXPECT_EQ(ids, (std::vector<int64_t>{3, 5}));
  sqlAndCompareResult(
      "SELECT DISTINCT f.a FROM f JOIN d ON f.d_k1 = d.k1 AND f.d_k2 = d.k2 "
      "WHERE d.dv = 2.5;",
      {});
}

void JoinCacheHistoryTest::createFilteredGroupTables() {
  sql("CREATE TABLE d0 (k1 INTEGER NOT NULL, k2 INTEGER NOT NULL, name TEXT "
      "ENCODING DICT(32), grp INTEGER, v INTEGER);");
  sql("CREATE TABLE d1 (k1 INTEGER NOT NULL, k2 INTEGER NOT NULL, name TEXT "
      "ENCODING DICT(32), grp INTEGER, dv DOUBLE);");
  sql("CREATE TABLE f0 (id INTEGER NOT NULL, d0_k1 INTEGER NOT NULL, d0_k2 "
      "INTEGER NOT NULL, d1_k1 INTEGER NOT NULL, d1_k2 INTEGER NOT NULL, a "
      "INTEGER, b INTEGER NOT NULL, v INTEGER, s TEXT ENCODING DICT(32));");
  sql("CREATE TABLE f1 (id INTEGER NOT NULL, d0_k1 INTEGER NOT NULL, d0_k2 "
      "INTEGER NOT NULL, d1_k1 INTEGER NOT NULL, a INTEGER, v INTEGER);");
}

const std::array<std::string, 9> JoinCacheHistoryTest::filteredGroupQueries{
    "SELECT d.name, COUNT(DISTINCT f.a) FROM f1 f JOIN d0 d ON f.d0_k1 = d.k1 "
    "AND f.d0_k2 = d.k2 WHERE f.d0_k2 > 0 GROUP BY d.name;",
    "SELECT f.s, COUNT(DISTINCT f.a) FROM f0 f JOIN d0 d ON f.d0_k1 = d.k1 AND "
    "f.d0_k2 = d.k2 GROUP BY f.s;",
    "SELECT d.name, f1.id, f1.v FROM f0 f1 JOIN d1 d ON f1.d1_k1 = d.k1 AND "
    "f1.d1_k2 = d.k2 WHERE f1.v = (SELECT MIN(f2.v) FROM f0 f2 WHERE f2.d1_k1 "
    "= f1.d1_k1);",
    "SELECT DISTINCT d.grp, d.name FROM d1 d JOIN f0 n ON TRUE WHERE d.dv "
    "BETWEEN 3.0 AND 3.0;",
    "SELECT f1.id, f1.d1_k1, f1.v FROM f1 f1 WHERE f1.v = (SELECT MIN(f2.v) "
    "FROM f1 f2 WHERE f2.d1_k1 = f1.d1_k1);",
    "SELECT f1.id, f1.d1_k1, f1.v FROM f0 f1 WHERE f1.v = (SELECT MIN(f2.v) "
    "FROM f0 f2 WHERE f2.d1_k1 = f1.d1_k1 AND f2.b IS NOT NULL);",
    "SELECT d.k1, d.k2, COUNT(f.id) FROM d0 d LEFT JOIN f1 f ON f.d0_k1 = d.k1 "
    "AND f.d0_k2 = d.k2 GROUP BY d.k1, d.k2 HAVING COUNT(f.id) IS NOT NULL;",
    "SELECT d.k1, d.k2, d.grp, COUNT(DISTINCT f.d1_k1) FROM d0 d JOIN f0 f ON "
    "f.d0_k1 = d.k1 AND f.d0_k2 = d.k2 WHERE d.v IS NOT NULL GROUP BY d.k1, d.k2, "
    "d.grp;",
    "SELECT d.k1, d.k2, d.name, COUNT(f.b) FROM d1 d JOIN f0 f ON f.d1_k1 = "
    "d.k1 AND f.d1_k2 = d.k2 WHERE d.dv = 2.5 GROUP BY d.k1, d.k2, d.name;"};

TEST_P(JoinCacheHistoryTest, FilteredGroupAfterEightWarmups) {
  const auto restore = configureSession();
  createFilteredGroupTables();
  sql("INSERT INTO d0 VALUES (1, 1, 'one', 2, 3);");
  sql("INSERT INTO d1 VALUES (10, 20, 'ten', 3, 3.0);");
  sql("INSERT INTO f0 VALUES (21,1,1,10,20,7,1,8,'u'), (22,1,1,10,20,7,2,5,'u'), "
      "(23,1,1,10,20,NULL,2,NULL,'u');");
  sql("INSERT INTO f1 VALUES (31,1,1,10,7,6), (32,1,1,10,7,4);");

  TQueryResult plan;
  sql(plan, "EXPLAIN PLAN " + filteredGroupQueries.back());
  const auto& steps = plan.row_set.columns.at(0).data.str_col.at(0);
  ASSERT_NE(steps.find("RelLeftDeepInnerJoin"), std::string::npos) << steps;
  ASSERT_EQ(steps.find("STEP "), std::string::npos) << steps;

  // No ORDER BY, cache clearing, or extra SQL between the eight warmups and the read.
  const std::array<ExpectedResult, 9> expected{{{{"one", i(1)}},
                                                {{"u", i(1)}},
                                                {{"ten", i(22), i(5)}},
                                                {{i(3), "ten"}},
                                                {{i(32), i(10), i(4)}},
                                                {{i(22), i(10), i(5)}},
                                                {{i(1), i(1), i(2)}},
                                                {{i(1), i(1), i(2), i(1)}},
                                                {}}};
  for (size_t n = 0; n < filteredGroupQueries.size(); ++n) {
    SCOPED_TRACE(filteredGroupQueries[n]);
    ASSERT_NO_FATAL_FAILURE(sqlAndCompareResult(filteredGroupQueries[n], expected[n]));
  }
}

TEST_P(JoinCacheHistoryTest, EmptyBuildAfterEightWarmups) {
  const auto restore = configureSession();
  createFilteredGroupTables();
  sql("INSERT INTO d0 VALUES (3,4,'d',2,3), (1,3,NULL,NULL,5), "
      "(2,4,'d',0,4), (2,2,'d',1,3);");
  sql("INSERT INTO d1 VALUES (2,3,'d',3,3.0);");
  sql("INSERT INTO f0 VALUES (16,2,1,1,1,3,3,4,NULL), (17,3,4,2,3,6,1,NULL,'c');");
  sql("INSERT INTO f1 VALUES (12,2,4,3,NULL,6), (13,3,1,3,4,0);");

  const auto& q = filteredGroupQueries;
  sqlAndCompareResult(q[0], {{"d", i(0)}});
  sqlAndCompareResult(q[1], {{"c", i(1)}});
  sqlAndCompareResult(q[2], {});
  sqlAndCompareResult(q[3], {{i(3), "d"}});
  sqlAndCompareResult(q[4], {{i(13), i(3), i(0)}});
  sqlAndCompareResult(q[5], {{i(16), i(1), i(4)}});

  // Compare the four groups without adding an ORDER BY to the warmup.
  TQueryResult groups;
  sql(groups, q[6]);
  const auto& cols = groups.row_set.columns;
  ASSERT_EQ(3u, cols.size());
  for (const auto& c : cols) {
    ASSERT_EQ((std::vector<bool>(4, false)), c.nulls);
    ASSERT_EQ(4u, c.data.int_col.size());
  }
  std::vector<std::array<int64_t, 3>> rows;
  for (size_t r = 0; r < 4; ++r) {
    rows.push_back(
        {cols[0].data.int_col[r], cols[1].data.int_col[r], cols[2].data.int_col[r]});
  }
  std::sort(rows.begin(), rows.end());
  EXPECT_EQ((decltype(rows){{1, 3, 0}, {2, 2, 0}, {2, 4, 1}, {3, 4, 0}}), rows);

  sqlAndCompareResult(q[7], {{i(3), i(4), i(2), i(1)}});
  sqlAndCompareResult(q[8], {});
}

INSTANTIATE_TEST_SUITE_P(HashCache,
                         JoinCacheHistoryTest,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "Enabled" : "Disabled";
                         });

TEST_F(JoinShapeExecutionTest, FilteredJoinDoesNotReuseOtherBuildRows) {
  ScopeGuard restore = [recycler = g_enable_data_recycler,
                        hash = g_use_hashtable_cache,
                        results = g_use_query_resultset_cache] {
    g_enable_data_recycler = recycler;
    g_use_hashtable_cache = hash;
    g_use_query_resultset_cache = results;
  };
  g_enable_data_recycler = true;
  g_use_query_resultset_cache = false;
  for (const bool hash : {false, true}) {
    SCOPED_TRACE(hash);
    g_use_hashtable_cache = hash;
    for (const bool rewrites : {false, true}) {
      SCOPED_TRACE(rewrites);
      system_parameters_.enable_experimental_query_rewrites = rewrites;
      const std::string prefix =
          "SELECT d, COUNT(DISTINCT b) FROM jr_foo JOIN jr_bar ON a=d WHERE e=";
      const std::string suffix = " GROUP BY d ORDER BY d;";
      sqlAndCompareResult(prefix + "100" + suffix, {{i(1), i(1)}});
      sqlAndCompareResult(prefix + "300" + suffix, {{i(3), i(2)}});
      sqlAndCompareResult(prefix + "700" + suffix, {});
      sqlAndCompareResult(prefix + "100" + suffix, {{i(1), i(1)}});
    }
  }
}

TEST_F(JoinShapeExecutionTest, SingleScopeScalarKeepsLeftColumnAfterFiltering) {
  const ExpectedResult expected{{i(1), i(1), i(1)},
                                {i(1), i(3), i(1)},
                                {i(1), i(7), i(1)},
                                {i(3), i(1), i(3)},
                                {i(3), i(3), i(3)},
                                {i(3), i(7), i(3)},
                                {i(7), i(1), i(7)},
                                {i(7), i(3), i(7)},
                                {i(7), i(7), i(7)}};
  expectSameResultWithAndWithoutRewrites(
      "SELECT x.g, y.g, (SELECT x.g) FROM jr_baz x, jr_baz y "
      "WHERE x.g IS NOT NULL AND y.g IS NOT NULL ORDER BY 1, 2;",
      expected);
}

TEST_F(JoinShapeExecutionTest, PlansRejectMultipleOuterRowsInScalarProjection) {
  for (bool enabled : {false, true}) {
    system_parameters_.enable_experimental_query_rewrites = enabled;
    for (const std::string query :
         {"SELECT g, (SELECT SUM(l.g) FROM jr_baz l JOIN jr_baz r "
          "ON (SELECT o.g+l.g)=(SELECT o.g+r.g)) FROM jr_baz o;",
          "SELECT g, (SELECT SUM(w) FROM (SELECT SUM((SELECT x.g+o.g)) OVER () w "
          "FROM jr_baz x) t) FROM jr_baz o;"}) {
      queryAndAssertPartialException(
          "EXPLAIN CALCITE " + query,
          "Scalar SELECT without FROM referencing multiple outer scopes");
    }
    // Both aliases belong to the same outer row type.
    EXPECT_NO_THROW(
        explain("EXPLAIN CALCITE",
                "SELECT (SELECT x.g+y.g) FROM jr_baz x JOIN jr_baz y ON x.g=y.g;"));
  }
}

int main(int argc, char** argv) {
  g_enable_fsi = true;
  TestHelpers::init_logger_stderr_only(argc, argv);
  testing::InitGoogleTest(&argc, argv);

  int err{0};
  try {
    testing::AddGlobalTestEnvironment(new DBHandlerTestEnvironment);
    err = RUN_ALL_TESTS();
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
  }

  g_enable_fsi = false;

  return err;
}
