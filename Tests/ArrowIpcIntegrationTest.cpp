/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "TestHelpers.h"

#include <absl/strings/str_format.h>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <arrow/api.h>
#include <arrow/io/memory.h>
#include <arrow/ipc/api.h>
#include <arrow/result.h>
#include <arrow/status.h>
#include <sys/ipc.h>
#include <sys/shm.h>
#include <thrift/Thrift.h>
#include <thrift/protocol/TBinaryProtocol.h>
#include <thrift/transport/TBufferTransports.h>
#include <thrift/transport/TSocket.h>
#include <boost/program_options.hpp>
#include "Shared/SysDefinitions.h"
#include "Shared/ThriftJSONProtocolInclude.h"

#ifdef HAVE_CUDA
#include <arrow/gpu/cuda_api.h>
#endif

using namespace ::apache::thrift;
using namespace ::apache::thrift::protocol;
using namespace ::apache::thrift::transport;
using namespace std::literals;

#include "Logger/Logger.h"
#include "QueryEngine/CompilationOptions.h"
#include "Shared/ArrowUtil.h"
#include "Shared/ThriftClient.h"
#include "Shared/scope.h"

#include "gen-cpp/Heavy.h"

TSessionId g_session_id;
std::shared_ptr<HeavyClient> g_client;

#ifdef HAVE_CUDA
bool g_cpu_only{false};
#else
bool g_cpu_only{true};
#endif

#define SKIP_NO_GPU()                                        \
  if (g_cpu_only) {                                          \
    LOG(WARNING) << "GPU not available, skipping GPU tests"; \
    continue;                                                \
  }

namespace {

TQueryResult run_multiple_agg(const std::string& sql) {
  TQueryResult result;
  g_client->sql_execute(result, g_session_id, sql, false, "", -1, -1);
  return result;
}

class ArrowOutput {
 public:
  ArrowOutput(TDataFrame& tdf,
              const ExecutorDeviceType device_type,
              const TArrowTransport::type transport_method) {
    if (transport_method == TArrowTransport::WIRE) {
      auto const* buffer_data = reinterpret_cast<const uint8_t*>(tdf.df_buffer.data());
#if ARROW_VERSION_MAJOR >= 14
      auto buffer = std::make_shared<arrow::Buffer>(buffer_data, tdf.df_buffer.size());
      arrow::io::BufferReader reader(buffer);
#else
      arrow::io::BufferReader reader(buffer_data, tdf.df_buffer.size());
#endif
      ARROW_ASSIGN_OR_THROW(batch_reader,
                            arrow::ipc::RecordBatchStreamReader::Open(&reader));

      auto read_result = batch_reader->ReadNext(&record_batch);
      if (read_result.code() != arrow::StatusCode::OK || !record_batch) {
        LOG(WARNING) << "Unable to read record batch";
        schema = batch_reader->schema();
      } else {
        schema = record_batch->schema();
      }

    } else {
      if (device_type == ExecutorDeviceType::CPU) {
        key_t shmem_key = -1;
        std::memcpy(&shmem_key, tdf.df_handle.data(), sizeof(key_t));
        int shmem_id = shmget(shmem_key, tdf.df_size, 0666);
        if (shmem_id < 0) {
          throw std::runtime_error("Failed to get IPC memory segment.");
        }

        auto ipc_ptr = shmat(shmem_id, NULL, 0);
        if (reinterpret_cast<int64_t>(ipc_ptr) == -1) {
          throw std::runtime_error("Failed to attach to IPC memory segment.");
        }

        auto const* buffer_data = reinterpret_cast<const uint8_t*>(ipc_ptr);
#if ARROW_VERSION_MAJOR >= 14
        auto buffer = std::make_shared<arrow::Buffer>(buffer_data, tdf.df_size);
        arrow::io::BufferReader reader(buffer);
#else
        arrow::io::BufferReader reader(buffer_data, tdf.df_size);
#endif
        ARROW_ASSIGN_OR_THROW(batch_reader,
                              arrow::ipc::RecordBatchStreamReader::Open(&reader));
        auto read_result = batch_reader->ReadNext(&record_batch);
        if (!read_result.ok()) {
          LOG(WARNING) << "Unable to read record batch from shared memory buffer";
        }
        schema = batch_reader->schema();
      }
      if (device_type == ExecutorDeviceType::GPU) {
        // Read schema from IPC memory
        key_t shmem_key = -1;
        std::memcpy(&shmem_key, tdf.sm_handle.data(), sizeof(key_t));
        int shmem_id = shmget(shmem_key, tdf.sm_size, 0666);
        if (shmem_id < 0) {
          throw std::runtime_error("Failed to get IPC memory segment.");
        }

        auto ipc_ptr = shmat(shmem_id, NULL, 0);
        if (reinterpret_cast<int64_t>(ipc_ptr) == -1) {
          throw std::runtime_error("Failed to attach to IPC memory segment.");
        }

        auto const* buffer_data = reinterpret_cast<const uint8_t*>(ipc_ptr);
#if ARROW_VERSION_MAJOR >= 14
        auto buffer = std::make_shared<arrow::Buffer>(buffer_data, tdf.sm_size);
        arrow::io::BufferReader reader(buffer);
#else
        arrow::io::BufferReader reader(buffer_data, tdf.sm_size);
#endif
        auto message_reader = arrow::ipc::MessageReader::Open(&reader);

        // read schema
        std::unique_ptr<arrow::ipc::Message> schema_message;
        ARROW_ASSIGN_OR_THROW(schema_message, message_reader->ReadNextMessage());
        ARROW_ASSIGN_OR_THROW(schema,
                              arrow::ipc::ReadSchema(*schema_message, &dict_memo));

        // read dictionaries
        if (dict_memo.fields().num_fields() > 0) {
          ARROW_ASSIGN_OR_THROW(
              gpu_dict_batch_reader,
              arrow::ipc::RecordBatchStreamReader::Open(std::move(message_reader)));

          for (size_t i = 0; i < schema->fields().size(); i++) {
            auto field = schema->field(i);
            if (field->type()->id() == arrow::Type::DICTIONARY) {
              std::shared_ptr<arrow::RecordBatch> tmp_record_batch;
              ARROW_THROW_NOT_OK(gpu_dict_batch_reader->ReadNext(&tmp_record_batch));

              int64_t dict_id = -1;
              ARROW_ASSIGN_OR_THROW(dict_id,
                                    dict_memo.fields().GetFieldId({
                                        static_cast<int>(i),
                                    }));
              CHECK_GE(dict_id, 0);

              CHECK(!dict_memo.HasDictionary(dict_id));
              ARROW_THROW_NOT_OK(
                  dict_memo.AddDictionary(dict_id, tmp_record_batch->column(0)->data()));
            }
          }
        }
#ifdef HAVE_CUDA
        const size_t device_id = 0;
        arrow::cuda::CudaDeviceManager* manager;
        ARROW_ASSIGN_OR_THROW(manager, arrow::cuda::CudaDeviceManager::Instance());
        std::shared_ptr<arrow::cuda::CudaContext> context;
        ARROW_ASSIGN_OR_THROW(context, manager->GetContext(device_id));

        std::shared_ptr<arrow::cuda::CudaIpcMemHandle> cuda_handle;
        ARROW_ASSIGN_OR_THROW(cuda_handle,
                              arrow::cuda::CudaIpcMemHandle::FromBuffer(
                                  reinterpret_cast<void*>(tdf.df_handle.data())));

        std::shared_ptr<arrow::cuda::CudaBuffer> cuda_buffer;
        ARROW_ASSIGN_OR_THROW(cuda_buffer, context->OpenIpcBuffer(*cuda_handle));

        arrow::cuda::CudaBufferReader cuda_reader(cuda_buffer);

        std::unique_ptr<arrow::ipc::Message> message;
        ARROW_ASSIGN_OR_THROW(
            message, arrow::ipc::ReadMessage(&cuda_reader, arrow::default_memory_pool()));

        ARROW_ASSIGN_OR_THROW(
            record_batch,
            arrow::ipc::ReadRecordBatch(
                *message, schema, &dict_memo, arrow::ipc::IpcReadOptions::Defaults()));

        // Copy data to host for checking
        std::shared_ptr<arrow::Buffer> host_buffer;
        const int64_t size = cuda_buffer->size();
        ARROW_ASSIGN_OR_THROW(host_buffer,
                              AllocateBuffer(size, arrow::default_memory_pool()));
        ARROW_THROW_NOT_OK(cuda_buffer->CopyToHost(0, size, host_buffer->mutable_data()));

        arrow::io::BufferReader cpu_reader(host_buffer);
        ARROW_ASSIGN_OR_THROW(
            record_batch,
            arrow::ipc::ReadRecordBatch(record_batch->schema(),
                                        &dict_memo,
                                        arrow::ipc::IpcReadOptions::Defaults(),
                                        &cpu_reader));

#endif
      }
    }
  }
  std::shared_ptr<arrow::Schema> schema;
  std::shared_ptr<arrow::RecordBatchReader> batch_reader;
  std::shared_ptr<arrow::RecordBatch> record_batch;
  std::shared_ptr<arrow::RecordBatchReader> gpu_dict_batch_reader;
  arrow::ipc::DictionaryMemo dict_memo;

 private:
};

TDataFrame execute_arrow_ipc(
    const std::string& sql,
    const ExecutorDeviceType device_type,
    const size_t device_id = 0,
    const int32_t first_n = -1,
    const TArrowTransport::type transport_method = TArrowTransport::type::SHARED_MEMORY) {
  TDataFrame result;
  g_client->sql_execute_df(
      result,
      g_session_id,
      sql,
      device_type == ExecutorDeviceType::GPU ? TDeviceType::GPU : TDeviceType::CPU,
      0,
      first_n,
      transport_method);
  return result;
}

void deallocate_df(const TDataFrame& df,
                   const ExecutorDeviceType device_type,
                   const size_t device_id = 0) {
  g_client->deallocate_df(
      g_session_id,
      df,
      device_type == ExecutorDeviceType::GPU ? TDeviceType::GPU : TDeviceType::CPU,
      device_id);
}

void run_ddl_statement(const std::string& ddl) {
  run_multiple_agg(ddl);
}

// Verify that column types match
void test_scalar_values(const std::shared_ptr<arrow::RecordBatch>& read_batch) {
  using namespace arrow;
  using namespace std;

  ASSERT_EQ(read_batch->schema()->num_fields(), 6);

  const std::vector expected_types = {
      make_pair(Int16Type::type_id, Int16Type::type_name()),
      make_pair(Int32Type::type_id, Int32Type::type_name()),
      make_pair(Int64Type::type_id, Int64Type::type_name()),
      make_pair(Decimal128Type::type_id, Decimal128Type::type_name()),
      make_pair(FloatType::type_id, FloatType::type_name()),
      make_pair(DoubleType::type_id, DoubleType::type_name())};

  for (size_t i = 0; i < expected_types.size(); i++) {
    auto [type, type_name] = expected_types[i];

    const auto arr = read_batch->column(i);
    ASSERT_EQ(arr->type()->id(), type)
        << absl::StrFormat("Expected column %d to have type %s", i, type_name);
  }
}

void test_text_values(const std::shared_ptr<arrow::RecordBatch>& record_batch) {
  using namespace std;

  // string column
  ASSERT_EQ(record_batch->schema()->num_fields(), 1);
  auto column = record_batch->column(0);
  const auto& string_array = static_cast<const arrow::StringArray&>(*column);

  std::shared_ptr<arrow::StringArray> text_truth_array;
  {
    arrow::StringBuilder builder(arrow::default_memory_pool());
    ARROW_THROW_NOT_OK(
        builder.AppendValues(std::vector<std::string>{"hello", "", "world", "", "text"}));
    ARROW_THROW_NOT_OK(builder.Finish(&text_truth_array));
  }
  std::vector<bool> null_strings{0, 1, 0, 1, 0};
  for (int i = 0; i < string_array.length(); i++) {
    if (null_strings[i]) {
      ASSERT_TRUE(string_array.IsNull(i));
    } else {
      const auto str = string_array.GetString(i);
      ASSERT_EQ(str, text_truth_array->GetString(i));
    }
  }
}

// Verify that column types match
void test_array_values(const std::shared_ptr<arrow::RecordBatch>& read_batch) {
  using namespace arrow;
  using namespace std;

  const std::vector expected_types = {
      make_pair(BooleanType::type_id, BooleanType::type_name()),
      make_pair(Int8Type::type_id, Int8Type::type_name()),
      make_pair(Int16Type::type_id, Int16Type::type_name()),
      make_pair(Int32Type::type_id, Int32Type::type_name()),
      make_pair(Int64Type::type_id, Int64Type::type_name()),
      make_pair(FloatType::type_id, FloatType::type_name()),
      make_pair(DoubleType::type_id, DoubleType::type_name())};

  ASSERT_EQ(read_batch->schema()->num_fields(), 7);

  for (size_t i = 0; i < expected_types.size(); i++) {
    auto [type, type_name] = expected_types[i];

    const auto arr = read_batch->column(i);
    const auto& list = static_cast<const arrow::ListArray&>(*arr);
    ASSERT_EQ(list.value_type()->id(), type)
        << absl::StrFormat("Expected column %d to have type %s", i, type_name);
    std::string bool_expected = R"([
  [
    true,
    false,
    true
  ],
  [],
  null,
  [
    true,
    null,
    false
  ]
])";

    std::string expected = R"([
  [
    0,
    1,
    2
  ],
  [],
  null,
  [
    0,
    null,
    2
  ]
])";
    std::stringstream ss;
    ss << *arr;
    if (i == 0) {
      ASSERT_EQ(bool_expected, ss.str());
    } else {
      ASSERT_EQ(expected, ss.str());
    }
  }
}

void test_array_text_values(const std::shared_ptr<arrow::RecordBatch>& read_batch) {
  using namespace arrow;
  using namespace arrow::internal;
  ASSERT_EQ(read_batch->schema()->num_fields(), 1);

  const auto column = read_batch->column(0);
  const auto& list_array = dynamic_cast<arrow::ListArray&>(*column);

  std::vector<bool> null_values = {0, 0, 0, 1, 0};
  std::vector<std::vector<std::string>> values;

  for (int i = 0; i < list_array.length(); i++) {
    std::shared_ptr<Array> array = list_array.value_slice(i);
    const auto dict = dynamic_cast<DictionaryArray*>(array.get());
    if (!null_values[i]) {
      values.emplace_back(std::vector<std::string>());
      for (int j = 0; j < dict->indices()->length(); j++) {
        int64_t idx = dict->GetValueIndex(j);
        if (idx < 6) {
          values.back().emplace_back(
              dict->dictionary()->GetScalar(idx).ValueOrDie()->ToString());
        } else {
          values.back().emplace_back("");
        }
      }
    } else {
      ASSERT_EQ(dict->indices()->length(), 0);
    }
  }

  std::vector<std::vector<std::string>> expected = {
      {"hello", "world", "hello", "test", "world"},
      {"1", "2", "3"},
      {},
      {"hello", "", "world"}};
  ASSERT_EQ(expected, values);
}

}  // namespace

class ArrowIpcBasic : public ::testing::Test {
 protected:
  void SetUp() override {
    run_ddl_statement("DROP TABLE IF EXISTS arrow_ipc_test;");
    run_ddl_statement("DROP TABLE IF EXISTS test_data_scalars;");
    run_ddl_statement("DROP TABLE IF EXISTS test_data_text;");
    run_ddl_statement("DROP TABLE IF EXISTS test_data_array;");
    run_ddl_statement("DROP TABLE IF EXISTS test_data_array_text;");
    run_ddl_statement("DROP TABLE IF EXISTS test_data_not_null_dict;");
    run_ddl_statement("DROP TABLE IF EXISTS test_data_not_null_array;");

    run_ddl_statement(R"(
      CREATE TABLE
        arrow_ipc_test(x INT,
                       y DOUBLE,
                       t TEXT ENCODING DICT(32))
        WITH (FRAGMENT_SIZE=2);
    )");

    run_ddl_statement(R"(
        CREATE TABLE
          test_data_scalars(smallint_ SMALLINT,
                            int_ INT,
                            bigint_ BIGINT,
                            dec_ DECIMAL(12,3),
                            float_ FLOAT,
                            double_ DOUBLE);
    )");

    run_ddl_statement(R"(
        CREATE TABLE
          test_data_text(text_ TEXT ENCODING NONE);
    )");

    run_ddl_statement(R"(
        CREATE TABLE
          test_data_array(b  BOOLEAN[],
                          i1 TINYINT[],
                          i2 SMALLINT[],
                          i4 INT[],
                          i8 BIGINT[],
                          f4 FLOAT[],
                          f8 DOUBLE[]);
    )");

    run_ddl_statement(R"(
        CREATE TABLE
          test_data_array_text(t TEXT[] ENCODING DICT);
    )");

    run_ddl_statement(R"(
        CREATE TABLE
          test_data_not_null_dict(t TEXT NOT NULL ENCODING DICT(32));
    )");

    run_ddl_statement(R"(
        CREATE TABLE
          test_data_not_null_array(i INTEGER[] NOT NULL,
                                   t TEXT[] NOT NULL ENCODING DICT(32));
    )");

    run_ddl_statement("INSERT INTO arrow_ipc_test VALUES (1, 1.1, 'foo');");
    run_ddl_statement("INSERT INTO arrow_ipc_test VALUES (2, 2.1, NULL);");
    run_ddl_statement("INSERT INTO arrow_ipc_test VALUES (NULL, 3.1, 'bar');");
    run_ddl_statement("INSERT INTO arrow_ipc_test VALUES (4, NULL, 'hello');");
    run_ddl_statement("INSERT INTO arrow_ipc_test VALUES (5, 5.1, 'world');");

    run_ddl_statement(
        "INSERT INTO test_data_scalars VALUES (1, 2, 3, 123.456, 0.1, 0.001);");
    run_ddl_statement(
        "INSERT INTO test_data_scalars VALUES (1, 2, 3, 345.678, 0.1, 0.001);");

    run_ddl_statement("INSERT INTO test_data_text VALUES ('hello');");
    run_ddl_statement("INSERT INTO test_data_text VALUES (NULL);");
    run_ddl_statement("INSERT INTO test_data_text VALUES ('world');");
    run_ddl_statement("INSERT INTO test_data_text VALUES ('');");
    run_ddl_statement("INSERT INTO test_data_text VALUES ('text');");

    run_ddl_statement("INSERT INTO test_data_not_null_dict VALUES ('MAIL');");
    run_ddl_statement("INSERT INTO test_data_not_null_dict VALUES ('SHIP');");
    run_ddl_statement(
        "INSERT INTO test_data_not_null_array VALUES ({1, NULL, 3}, "
        "{'MAIL', NULL, 'SHIP'});");
    run_ddl_statement(
        "INSERT INTO test_data_not_null_array VALUES ({NULL, 5}, "
        "{'SHIP', 'MAIL'});");

    {
      std::string arr = "{0, 1, 2}";
      std::string barr = "{'true', 'false', 'true'}";
      std::string tarr = "{'hello', 'world', 'hello', 'test', 'world'}";
      std::string iarr = "{'1', '2', '3'}";
      std::string empty_arr = "{}";
      std::string null_arr = "NULL";
      std::string null_elem_arr = "{0, NULL, 2}";
      std::string null_elem_barr = "{'true', NULL, 'false'}";
      std::string null_elem_tarr = "{'hello', NULL, 'world'}";

      const std::vector vals = {make_pair(barr, arr),
                                make_pair(empty_arr, empty_arr),
                                make_pair(null_arr, null_arr),
                                make_pair(null_elem_barr, null_elem_arr)};
      for (const auto& val : vals) {
        auto [b, i] = val;
        std::string query = absl::StrFormat(
            "INSERT INTO test_data_array VALUES (%1$s, %2$s, %2$s, %2$s, %2$s, %2$s, "
            "%2$s);",
            b,
            i);
        run_ddl_statement(query);
      }

      for (const auto& t : {tarr, iarr, empty_arr, null_arr, null_elem_tarr}) {
        std::string query =
            absl::StrFormat("INSERT INTO test_data_array_text VALUES (%s);", t);
        run_ddl_statement(query);
      }
    }
  }

  void TearDown()
      override { /*run_ddl_statement("DROP TABLE IF EXISTS arrow_ipc_test;");*/
  }
};

TEST_F(ArrowIpcBasic, IpcWire) {
  auto data_frame = execute_arrow_ipc("SELECT * FROM arrow_ipc_test;",
                                      ExecutorDeviceType::CPU,
                                      0,
                                      -1,
                                      TArrowTransport::type::WIRE);
  auto df = ArrowOutput(data_frame, ExecutorDeviceType::CPU, TArrowTransport::type::WIRE);

  ASSERT_EQ(df.schema->num_fields(), 3);

  // int column
  auto int_array = df.record_batch->column(0);
  ASSERT_EQ(int_array->type()->id(), arrow::Type::type::INT32);
  std::shared_ptr<arrow::Array> int_truth_array;
  {
    arrow::Int32Builder builder(arrow::default_memory_pool());
    ARROW_THROW_NOT_OK(builder.AppendValues(std::vector<int32_t>{1, 2, 3, 4, 5},
                                            std::vector<bool>{1, 1, 0, 1, 1}));
    ARROW_THROW_NOT_OK(builder.Finish(&int_truth_array));
  }
  ASSERT_TRUE(int_array->Equals(int_truth_array));

  // double column
  auto double_array = df.record_batch->column(1);
  ASSERT_EQ(double_array->type()->id(), arrow::Type::type::DOUBLE);
  std::shared_ptr<arrow::Array> double_truth_array;
  {
    arrow::DoubleBuilder builder(arrow::default_memory_pool());
    ARROW_THROW_NOT_OK(builder.AppendValues(std::vector<double>{1.1, 2.1, 3.1, 4.1, 5.1},
                                            std::vector<bool>{1, 1, 1, 0, 1}));
    ARROW_THROW_NOT_OK(builder.Finish(&double_truth_array));
  }
  ASSERT_TRUE(double_array->ApproxEquals(double_truth_array));

  // string column
  auto string_array = df.record_batch->column(2);
  ASSERT_EQ(string_array->type()->id(), arrow::Type::type::DICTIONARY);
  std::shared_ptr<arrow::Array> text_truth_array;
  {
    arrow::StringBuilder builder(arrow::default_memory_pool());
    ARROW_THROW_NOT_OK(builder.AppendValues(
        std::vector<std::string>{"foo", "", "bar", "hello", "world"}));
    ARROW_THROW_NOT_OK(builder.Finish(&text_truth_array));
  }
  const auto& dict_array = static_cast<const arrow::DictionaryArray&>(*string_array);
  const auto& indices = static_cast<const arrow::Int32Array&>(*dict_array.indices());
  const auto& dictionary =
      static_cast<const arrow::StringArray&>(*dict_array.dictionary());
  const auto& truth_strings = static_cast<const arrow::StringArray&>(*text_truth_array);
  std::vector<bool> null_strings{1, 0, 1, 1, 1};
  for (int i = 0; i < string_array->length(); i++) {
    if (!null_strings[i]) {
      ASSERT_TRUE(indices.IsNull(i));
    } else {
      const auto index = indices.Value(i);
      const auto str = dictionary.GetString(index);
      ASSERT_EQ(str, truth_strings.GetString(i));
    }
  }
}

TEST_F(ArrowIpcBasic, IpcWireSparseDictionaryColumns) {
  constexpr int32_t row_count = 20000;
  const std::string table = "test_data_sparse_dict";
  run_ddl_statement("DROP TABLE IF EXISTS " + table + ";");
  run_ddl_statement("CREATE TABLE " + table +
                    "(id INTEGER, a TEXT ENCODING DICT(32), c TEXT ENCODING DICT(32), "
                    "b TEXT ENCODING DICT(32));");
  ScopeGuard drop_table = [&] {
    EXPECT_NO_THROW(run_ddl_statement("DROP TABLE " + table + ";"));
  };

  // The two 20001-entry dictionaries use sparse builders (eligible for parallel
  // setup with the pipeline enabled); the intervening 6-entry dictionary is bulk copied.
  std::vector<TColumn> input(4);
  for (auto& column : input) {
    column.nulls.assign(row_count + 1, false);
  }
  for (int32_t id = 0; id <= row_count; ++id) {
    input[0].data.int_col.push_back(id);
    input[1].data.str_col.push_back("a" + std::to_string(id));
    input[2].data.str_col.push_back(id ? "c" + std::to_string(id % 5) : "c-unused");
    input[3].data.str_col.push_back("b" + std::to_string(id * 7));
  }
  g_client->load_table_binary_columnar(g_session_id, table, input, {});
  auto frame = execute_arrow_ipc("SELECT id, a, c, b FROM " + table + " WHERE id > 0;",
                                 ExecutorDeviceType::CPU,
                                 0,
                                 -1,
                                 TArrowTransport::WIRE);
  ASSERT_FALSE(frame.df_buffer.empty());
  ArrowOutput df(frame, ExecutorDeviceType::CPU, TArrowTransport::WIRE);
  const auto& batch = df.record_batch;
  ASSERT_TRUE(batch);
  const auto status = batch->ValidateFull();
  ASSERT_TRUE(status.ok()) << status.ToString();
  ASSERT_THAT(batch->schema()->field_names(),
              ::testing::ElementsAre("id", "a", "c", "b"));
  ASSERT_EQ(batch->num_rows(), row_count);
  const auto ids = std::dynamic_pointer_cast<arrow::Int32Array>(batch->column(0));
  ASSERT_TRUE(ids);
  ASSERT_EQ(ids->null_count(), 0);
  std::vector<bool> seen(row_count, false);
  for (int64_t row = 0; row < row_count; ++row) {
    const auto id = ids->Value(row);
    ASSERT_GE(id, 1);
    ASSERT_LE(id, row_count);
    ASSERT_FALSE(seen[id - 1]) << "duplicate id " << id;
    seen[id - 1] = true;
  }
  for (int col = 1; col < 4; ++col) {
    SCOPED_TRACE(::testing::Message() << "column " << col);
    const auto array =
        std::dynamic_pointer_cast<arrow::DictionaryArray>(batch->column(col));
    ASSERT_TRUE(array);
    const auto indices = std::dynamic_pointer_cast<arrow::Int32Array>(array->indices());
    const auto dict = std::dynamic_pointer_cast<arrow::StringArray>(array->dictionary());
    ASSERT_TRUE(indices);
    ASSERT_TRUE(dict);
    ASSERT_EQ(indices->null_count(), 0);
    ASSERT_EQ(dict->null_count(), 0);
    ASSERT_EQ(dict->length(), col == 2 ? 6 : row_count);
    // Only the bulk dictionary should contain the value from the excluded row.
    if (col == 2) {
      bool has_unused = false;
      for (int64_t i = 0; i < dict->length(); ++i) {
        has_unused |= dict->GetString(i) == "c-unused";
      }
      ASSERT_TRUE(has_unused);
    }
    for (int64_t row = 0; row < row_count; ++row) {
      const auto idx = indices->Value(row);
      ASSERT_GE(idx, 0) << "row " << row;
      ASSERT_LT(idx, dict->length()) << "row " << row;
      const auto id = ids->Value(row);
      const auto& expected = input[col].data.str_col[id];
      ASSERT_EQ(dict->GetString(idx), expected) << "row " << row << ", id " << id;
    }
  }
}

TEST_F(ArrowIpcBasic, IpcWireNotNullDictionary) {
  auto data_frame = execute_arrow_ipc("SELECT t FROM test_data_not_null_dict ORDER BY t;",
                                      ExecutorDeviceType::CPU,
                                      0,
                                      -1,
                                      TArrowTransport::type::WIRE);
  auto df = ArrowOutput(data_frame, ExecutorDeviceType::CPU, TArrowTransport::type::WIRE);

  ASSERT_EQ(df.schema->num_fields(), 1);
  ASSERT_EQ(df.record_batch->num_rows(), 2);
  const auto& dictionary_array =
      static_cast<const arrow::DictionaryArray&>(*df.record_batch->column(0));
  const auto& indices =
      static_cast<const arrow::Int32Array&>(*dictionary_array.indices());
  const auto& dictionary =
      static_cast<const arrow::StringArray&>(*dictionary_array.dictionary());
  ASSERT_FALSE(indices.IsNull(0));
  ASSERT_FALSE(indices.IsNull(1));
  EXPECT_EQ("MAIL", dictionary.GetString(indices.Value(0)));
  EXPECT_EQ("SHIP", dictionary.GetString(indices.Value(1)));
}

TEST_F(ArrowIpcBasic, IpcWireNotNullArrays) {
  auto data_frame = execute_arrow_ipc("SELECT i, t FROM test_data_not_null_array;",
                                      ExecutorDeviceType::CPU,
                                      0,
                                      -1,
                                      TArrowTransport::type::WIRE);
  auto df = ArrowOutput(data_frame, ExecutorDeviceType::CPU, TArrowTransport::type::WIRE);

  ASSERT_EQ(df.schema->num_fields(), 2);
  ASSERT_EQ(df.record_batch->num_rows(), 2);

  const auto& integer_list =
      static_cast<const arrow::ListArray&>(*df.record_batch->column(0));
  ASSERT_FALSE(integer_list.IsNull(0));
  const auto integer_values =
      std::static_pointer_cast<arrow::Int32Array>(integer_list.value_slice(0));
  ASSERT_EQ(integer_values->length(), 3);
  EXPECT_EQ(1, integer_values->Value(0));
  EXPECT_TRUE(integer_values->IsNull(1));
  EXPECT_EQ(3, integer_values->Value(2));

  const auto& string_list =
      static_cast<const arrow::ListArray&>(*df.record_batch->column(1));
  ASSERT_FALSE(string_list.IsNull(0));
  const auto dictionary_values =
      std::static_pointer_cast<arrow::DictionaryArray>(string_list.value_slice(0));
  ASSERT_EQ(dictionary_values->length(), 3);
  const auto& indices =
      static_cast<const arrow::Int32Array&>(*dictionary_values->indices());
  const auto& dictionary =
      static_cast<const arrow::StringArray&>(*dictionary_values->dictionary());
  EXPECT_EQ("MAIL", dictionary.GetString(indices.Value(0)));
  EXPECT_TRUE(indices.IsNull(1));
  EXPECT_EQ("SHIP", dictionary.GetString(indices.Value(2)));

  const auto second_integer_values =
      std::static_pointer_cast<arrow::Int32Array>(integer_list.value_slice(1));
  ASSERT_EQ(second_integer_values->length(), 2);
  EXPECT_TRUE(second_integer_values->IsNull(0));
  EXPECT_EQ(5, second_integer_values->Value(1));

  const auto second_dictionary_values =
      std::static_pointer_cast<arrow::DictionaryArray>(string_list.value_slice(1));
  ASSERT_EQ(second_dictionary_values->length(), 2);
  const auto& second_indices =
      static_cast<const arrow::Int32Array&>(*second_dictionary_values->indices());
  const auto& second_dictionary =
      static_cast<const arrow::StringArray&>(*second_dictionary_values->dictionary());
  EXPECT_EQ("SHIP", second_dictionary.GetString(second_indices.Value(0)));
  EXPECT_EQ("MAIL", second_dictionary.GetString(second_indices.Value(1)));
}

namespace {

void check_cpu_dataframe(TDataFrame& data_frame) {
  ASSERT_TRUE(data_frame.df_size > 0);

  auto df =
      ArrowOutput(data_frame, ExecutorDeviceType::CPU, TArrowTransport::SHARED_MEMORY);

  ASSERT_EQ(df.schema->num_fields(), 3);

  // int column
  auto int_array = df.record_batch->column(0);
  ASSERT_EQ(int_array->type()->id(), arrow::Type::type::INT32);
  std::shared_ptr<arrow::Array> int_truth_array;
  {
    arrow::Int32Builder builder(arrow::default_memory_pool());
    ARROW_THROW_NOT_OK(builder.AppendValues(std::vector<int32_t>{1, 2, 3, 4, 5},
                                            std::vector<bool>{1, 1, 0, 1, 1}));
    ARROW_THROW_NOT_OK(builder.Finish(&int_truth_array));
  }
  ASSERT_TRUE(int_array->Equals(int_truth_array));

  // double column
  auto double_array = df.record_batch->column(1);
  ASSERT_EQ(double_array->type()->id(), arrow::Type::type::DOUBLE);
  std::shared_ptr<arrow::Array> double_truth_array;
  {
    arrow::DoubleBuilder builder(arrow::default_memory_pool());
    ARROW_THROW_NOT_OK(builder.AppendValues(std::vector<double>{1.1, 2.1, 3.1, 4.1, 5.1},
                                            std::vector<bool>{1, 1, 1, 0, 1}));
    ARROW_THROW_NOT_OK(builder.Finish(&double_truth_array));
  }
  ASSERT_TRUE(double_array->ApproxEquals(double_truth_array));

  // string column
  auto string_array = df.record_batch->column(2);
  ASSERT_EQ(string_array->type()->id(), arrow::Type::type::DICTIONARY);
  std::shared_ptr<arrow::Array> text_truth_array;
  {
    arrow::StringBuilder builder(arrow::default_memory_pool());
    ARROW_THROW_NOT_OK(builder.AppendValues(
        std::vector<std::string>{"foo", "", "bar", "hello", "world"}));
    ARROW_THROW_NOT_OK(builder.Finish(&text_truth_array));
  }
  const auto& dict_array = static_cast<const arrow::DictionaryArray&>(*string_array);
  const auto& indices = static_cast<const arrow::Int32Array&>(*dict_array.indices());
  const auto& dictionary =
      static_cast<const arrow::StringArray&>(*dict_array.dictionary());
  const auto& truth_strings = static_cast<const arrow::StringArray&>(*text_truth_array);
  std::vector<bool> null_strings{1, 0, 1, 1, 1};
  for (int i = 0; i < string_array->length(); i++) {
    if (!null_strings[i]) {
      ASSERT_TRUE(indices.IsNull(i));
    } else {
      const auto index = indices.Value(i);
      const auto str = dictionary.GetString(index);
      ASSERT_EQ(str, truth_strings.GetString(i));
    }
  }
}

}  // namespace

TEST_F(ArrowIpcBasic, IpcCpu) {
  auto data_frame =
      execute_arrow_ipc("SELECT * FROM arrow_ipc_test;", ExecutorDeviceType::CPU);

  check_cpu_dataframe(data_frame);

  deallocate_df(data_frame, ExecutorDeviceType::CPU);
}

TEST_F(ArrowIpcBasic, IpcCpuSharedMemoryIsDetachedByServer) {
  key_t key = IPC_PRIVATE;
  const auto frame = execute_arrow_ipc("SELECT text_ FROM test_data_text;",
                                       ExecutorDeviceType::CPU,
                                       0,
                                       -1,
                                       TArrowTransport::SHARED_MEMORY);
  ScopeGuard release = [&] {
    if (key != IPC_PRIVATE) {
      // SysV can look up an existing segment by key with size zero. Release only
      // the validated CPU data handle, independently of the remaining metadata.
      TDataFrame cpu_frame;
      cpu_frame.df_handle = frame.df_handle;
      cpu_frame.df_size = 0;
      EXPECT_NO_THROW(deallocate_df(cpu_frame, ExecutorDeviceType::CPU));
    }
  };
  ASSERT_EQ(frame.df_handle.size(), sizeof(key));
  std::memcpy(&key, frame.df_handle.data(), sizeof(key));
  ASSERT_NE(key, IPC_PRIVATE);
  ASSERT_TRUE(frame.sm_handle.empty());
  ASSERT_GT(frame.df_size, 0);
  // IPC_STAT observes the server's mapping count without attaching a client.
  const int segment = shmget(key, frame.df_size, 0);
  ASSERT_GE(segment, 0);
  struct shmid_ds info {};
  ASSERT_EQ(shmctl(segment, IPC_STAT, &info), 0);
  EXPECT_EQ(info.shm_nattch, 0U);
}

TEST_F(ArrowIpcBasic, IpcCpuDictionarySubquery) {
  auto data_frame = execute_arrow_ipc(
      R"(SELECT CASE WHEN x IS NOT NULL THEN t ELSE 'baz' END FROM arrow_ipc_test ORDER BY 1;)",
      ExecutorDeviceType::CPU);

  ASSERT_TRUE(data_frame.df_size > 0);

  auto df =
      ArrowOutput(data_frame, ExecutorDeviceType::CPU, TArrowTransport::SHARED_MEMORY);
  ASSERT_EQ(df.schema->num_fields(), 1);

  // string column
  auto string_array = df.record_batch->column(0);
  ASSERT_EQ(string_array->type()->id(), arrow::Type::type::DICTIONARY);
  std::shared_ptr<arrow::Array> text_truth_array;
  {
    arrow::StringBuilder builder(arrow::default_memory_pool());
    ARROW_THROW_NOT_OK(builder.AppendValues(
        std::vector<std::string>{"baz", "foo", "hello", "world", ""}));
    ARROW_THROW_NOT_OK(builder.Finish(&text_truth_array));
  }
  const auto& dict_array = static_cast<const arrow::DictionaryArray&>(*string_array);
  const auto& indices = static_cast<const arrow::Int32Array&>(*dict_array.indices());
  const auto& dictionary =
      static_cast<const arrow::StringArray&>(*dict_array.dictionary());
  const auto& truth_strings = static_cast<const arrow::StringArray&>(*text_truth_array);
  std::vector<bool> null_strings{1, 1, 1, 1, 0};
  for (int i = 0; i < string_array->length(); i++) {
    if (!null_strings[i]) {
      EXPECT_TRUE(indices.IsNull(i));
    } else {
      const auto index = indices.Value(i);
      const auto str = dictionary.GetString(index);
      EXPECT_EQ(str, truth_strings.GetString(i));
    }
  }

  deallocate_df(data_frame, ExecutorDeviceType::CPU);
}

TEST_F(ArrowIpcBasic, IpcCpuWithCpuExecution) {
  g_client->set_execution_mode(g_session_id, TExecuteMode::CPU);
  ScopeGuard reset_execution_mode = [&] {
    g_client->set_execution_mode(g_session_id, TExecuteMode::GPU);
  };

  auto data_frame =
      execute_arrow_ipc("SELECT * FROM arrow_ipc_test;", ExecutorDeviceType::CPU);

  check_cpu_dataframe(data_frame);

  deallocate_df(data_frame, ExecutorDeviceType::CPU);
}

TEST_F(ArrowIpcBasic, IpcCpuScalarValues) {
  auto data_frame =
      execute_arrow_ipc("SELECT * FROM test_data_scalars;", ExecutorDeviceType::CPU);

  ASSERT_TRUE(data_frame.df_size > 0);

  auto df =
      ArrowOutput(data_frame, ExecutorDeviceType::CPU, TArrowTransport::SHARED_MEMORY);

  test_scalar_values(df.record_batch);

  deallocate_df(data_frame, ExecutorDeviceType::CPU);
}

TEST_F(ArrowIpcBasic, IpcGpuScalarValues) {
  const size_t device_id = 0;
  if (g_cpu_only) {
    LOG(ERROR) << "Test not valid in CPU mode.";
    return;
  }
  auto data_frame = execute_arrow_ipc(
      "SELECT * FROM test_data_scalars;", ExecutorDeviceType::GPU, device_id);

  ASSERT_TRUE(data_frame.df_size > 0);
#ifdef HAVE_CUDA
  auto df =
      ArrowOutput(data_frame, ExecutorDeviceType::GPU, TArrowTransport::SHARED_MEMORY);

  test_scalar_values(df.record_batch);
#else
  ASSERT_TRUE(false) << "Test should be skipped in CPU-only mode!";
#endif
  deallocate_df(data_frame, ExecutorDeviceType::GPU);
}

TEST_F(ArrowIpcBasic, IpcCpuTextValues) {
  auto data_frame =
      execute_arrow_ipc("SELECT * FROM test_data_text;", ExecutorDeviceType::CPU);

  ASSERT_TRUE(data_frame.df_size > 0);

  auto df =
      ArrowOutput(data_frame, ExecutorDeviceType::CPU, TArrowTransport::SHARED_MEMORY);

  test_text_values(df.record_batch);

  deallocate_df(data_frame, ExecutorDeviceType::CPU);
}

TEST_F(ArrowIpcBasic, IpcCpuArrayValues) {
  auto data_frame =
      execute_arrow_ipc("SELECT * FROM test_data_array;", ExecutorDeviceType::CPU);

  ASSERT_TRUE(data_frame.df_size > 0);

  auto df =
      ArrowOutput(data_frame, ExecutorDeviceType::CPU, TArrowTransport::SHARED_MEMORY);

  test_array_values(df.record_batch);

  deallocate_df(data_frame, ExecutorDeviceType::CPU);
}

TEST_F(ArrowIpcBasic, IpcCpuArrayTextValues) {
  auto data_frame =
      execute_arrow_ipc("SELECT * FROM test_data_array_text;", ExecutorDeviceType::CPU);

  ASSERT_TRUE(data_frame.df_size > 0);

  auto df =
      ArrowOutput(data_frame, ExecutorDeviceType::CPU, TArrowTransport::SHARED_MEMORY);

  test_array_text_values(df.record_batch);

  deallocate_df(data_frame, ExecutorDeviceType::CPU);
}

TEST_F(ArrowIpcBasic, IpcGpu) {
  const size_t device_id = 0;
  if (g_cpu_only) {
    LOG(ERROR) << "Test not valid in CPU mode.";
    return;
  }
  auto data_frame = execute_arrow_ipc(
      "SELECT * FROM arrow_ipc_test;", ExecutorDeviceType::GPU, device_id);
  auto ipc_handle = data_frame.sm_handle;
  auto ipc_handle_size = data_frame.sm_size;

  ASSERT_TRUE(ipc_handle_size > 0);

#ifdef HAVE_CUDA
  auto df =
      ArrowOutput(data_frame, ExecutorDeviceType::GPU, TArrowTransport::SHARED_MEMORY);

  // int column
  auto int_array = df.record_batch->column(0);
  ASSERT_EQ(int_array->type()->id(), arrow::Type::type::INT32);
  std::shared_ptr<arrow::Array> int_truth_array;
  {
    arrow::Int32Builder builder(arrow::default_memory_pool());
    ARROW_THROW_NOT_OK(builder.AppendValues(std::vector<int32_t>{1, 2, 3, 4, 5},
                                            std::vector<bool>{1, 1, 0, 1, 1}));
    ARROW_THROW_NOT_OK(builder.Finish(&int_truth_array));
  }
  ASSERT_TRUE(int_array->Equals(int_truth_array));

  // double column
  auto double_array = df.record_batch->column(1);
  ASSERT_EQ(double_array->type()->id(), arrow::Type::type::DOUBLE);
  std::shared_ptr<arrow::Array> double_truth_array;
  {
    arrow::DoubleBuilder builder(arrow::default_memory_pool());
    ARROW_THROW_NOT_OK(builder.AppendValues(std::vector<double>{1.1, 2.1, 3.1, 4.1, 5.1},
                                            std::vector<bool>{1, 1, 1, 0, 1}));
    ARROW_THROW_NOT_OK(builder.Finish(&double_truth_array));
  }
  ASSERT_TRUE(double_array->ApproxEquals(double_truth_array));

  // string column
  auto string_array = df.record_batch->column(2);
  ASSERT_EQ(string_array->type()->id(), arrow::Type::type::DICTIONARY);
  std::shared_ptr<arrow::Array> text_truth_array;
  {
    arrow::StringBuilder builder(arrow::default_memory_pool());
    ARROW_THROW_NOT_OK(builder.AppendValues(
        std::vector<std::string>{"foo", "", "bar", "hello", "world"}));
    ARROW_THROW_NOT_OK(builder.Finish(&text_truth_array));
  }
  const auto& dict_array = static_cast<const arrow::DictionaryArray&>(*string_array);
  const auto& indices = static_cast<const arrow::Int32Array&>(*dict_array.indices());
  const auto& dictionary =
      static_cast<const arrow::StringArray&>(*dict_array.dictionary());
  const auto& truth_strings = static_cast<const arrow::StringArray&>(*text_truth_array);
  std::vector<bool> null_strings{1, 0, 1, 1, 1};
  for (int i = 0; i < string_array->length(); i++) {
    if (!null_strings[i]) {
      ASSERT_TRUE(indices.IsNull(i));
    } else {
      const auto index = indices.Value(i);
      const auto str = dictionary.GetString(index);
      ASSERT_EQ(str, truth_strings.GetString(i));
    }
  }
#else
  ASSERT_TRUE(false) << "Test should be skipped in CPU-only mode!";
#endif
  deallocate_df(data_frame, ExecutorDeviceType::GPU);
}

TEST_F(ArrowIpcBasic, IpcGpuWithCpuQuery) {
  const size_t device_id = 0;
  if (g_cpu_only) {
    LOG(ERROR) << "Test not valid in CPU mode.";
    return;
  }

  g_client->set_execution_mode(g_session_id, TExecuteMode::CPU);
  ScopeGuard reset_execution_mode = [&] {
    g_client->set_execution_mode(g_session_id, TExecuteMode::GPU);
  };

  EXPECT_ANY_THROW(execute_arrow_ipc(
      "SELECT * FROM arrow_ipc_test;", ExecutorDeviceType::GPU, device_id));
}

void check_empty_result_validity(const std::string& query,
                                 const std::vector<std::string>& expected_fields) {
  // Make following an int32_t type to match ArrowOutput::num_fields()
  const int32_t num_expected_fields = static_cast<int32_t>(expected_fields.size());
  {  // wire transport
    auto data_frame =
        execute_arrow_ipc(query, ExecutorDeviceType::CPU, 0, -1, TArrowTransport::WIRE);

    auto df = ArrowOutput(data_frame, ExecutorDeviceType::CPU, TArrowTransport::WIRE);

    ASSERT_EQ(df.schema->num_fields(), num_expected_fields);

    EXPECT_THAT(df.schema->field_names(),
                ::testing::UnorderedElementsAreArray(expected_fields));
  }

  {  // shared memory transport
    auto data_frame = execute_arrow_ipc(
        query, ExecutorDeviceType::CPU, 0, -1, TArrowTransport::SHARED_MEMORY);

    auto df =
        ArrowOutput(data_frame, ExecutorDeviceType::CPU, TArrowTransport::SHARED_MEMORY);

    ASSERT_EQ(df.schema->num_fields(), num_expected_fields);

    EXPECT_THAT(df.schema->field_names(),
                ::testing::UnorderedElementsAreArray(expected_fields));
  }
}

TEST_F(ArrowIpcBasic, EmptyResultSet) {
  char const* drop_flights = "DROP TABLE IF EXISTS flights;";
  run_ddl_statement(drop_flights);
  std::string create_flights =
      "CREATE TABLE flights (id INT, plane_model TEXT ENCODING DICT(32), dest_city TEXT "
      "ENCODING DICT(32)) WITH (fragment_size = 2);";
  run_ddl_statement(create_flights);
  std::vector<std::pair<int, std::string>> plane_models;
  for (int i = 1; i < 10; i++) {
    plane_models.emplace_back(i, "B-" + std::to_string(i));
  }

  for (const auto& [id, plane_model] : plane_models) {
    for (auto dest_city : {"Austin", "Dallas", "Chicago"}) {
      std::string const insert = absl::StrFormat(
          "INSERT INTO flights VALUES (%d, '%s', '%s');", id, plane_model, dest_city);
      run_multiple_agg(insert);
    }
  }

  // group by
  {
    const std::string query =
        "SELECT plane_model, COUNT(*) FROM flights WHERE id < -1 GROUP BY plane_model;";

    std::vector<std::string> expected_fields{"plane_model", "EXPR$1"};

    check_empty_result_validity(query, expected_fields);
  }

  // projection
  {
    const std::string query = "SELECT * FROM flights WHERE id < -1;";

    const std::vector<std::string> expected_fields{"plane_model", "id", "dest_city"};

    check_empty_result_validity(query, expected_fields);
  }

  // non-empty projection result, but empty when offset is taken into account
  {
    const std::string query =
        "SELECT * FROM flights WHERE id > 5 ORDER BY id LIMIT 50 OFFSET 50;";

    const std::vector<std::string> expected_fields{"plane_model", "id", "dest_city"};

    check_empty_result_validity(query, expected_fields);
  }

  // non-empty group by result, but empty when offset is taken into account
  {
    const std::string query =
        "SELECT dest_city, COUNT(*) AS n, AVG(id) AS avg_id FROM flights GROUP BY "
        "dest_city "
        "ORDER "
        "BY n DESC LIMIT 5 OFFSET 50;";

    const std::vector<std::string> expected_fields{"dest_city", "n", "avg_id"};

    check_empty_result_validity(query, expected_fields);
  }
}

namespace {

// Serialize a 2D point to little-endian ISO WKB.
std::string make_wkb_point(double x, double y) {
  std::string wkb;
  wkb.push_back('\x01');
  const uint32_t type = 1;  // wkbPoint
  wkb.append(reinterpret_cast<const char*>(&type), 4);
  wkb.append(reinterpret_cast<const char*>(&x), 8);
  wkb.append(reinterpret_cast<const char*>(&y), 8);
  return wkb;
}

// Assert that every LinearRing in a little-endian WKB Polygon or
// MultiPolygon is closed: storage may drop the duplicated closing
// point, but WKB consumers require closed rings.
void assert_wkb_rings_closed(const std::string& wkb) {
  auto read_u32 = [&](size_t off) {
    uint32_t v;
    std::memcpy(&v, wkb.data() + off, 4);
    return v;
  };
  auto check_ring = [&](size_t& o) {
    const uint32_t n = read_u32(o);
    o += 4;
    ASSERT_GE(n, 4u) << "LinearRing with fewer than 4 points";
    ASSERT_EQ(
        0, std::memcmp(wkb.data() + o, wkb.data() + o + (n - 1) * 16, 16))
        << "LinearRing is not closed";
    o += static_cast<size_t>(n) * 16;
  };
  ASSERT_EQ(wkb[0], '\x01') << "expected little-endian WKB";
  const uint32_t geom_type = read_u32(1);
  size_t off = 5;
  if (geom_type == 3) {  // wkbPolygon
    const uint32_t num_rings = read_u32(off);
    off += 4;
    for (uint32_t r = 0; r < num_rings; ++r) {
      check_ring(off);
    }
  } else if (geom_type == 6) {  // wkbMultiPolygon
    const uint32_t num_polys = read_u32(off);
    off += 4;
    for (uint32_t p = 0; p < num_polys; ++p) {
      ASSERT_EQ(wkb[off], '\x01');
      ASSERT_EQ(read_u32(off + 1), 3u) << "expected wkbPolygon member";
      off += 5;
      const uint32_t num_rings = read_u32(off);
      off += 4;
      for (uint32_t r = 0; r < num_rings; ++r) {
        check_ring(off);
      }
    }
  } else {
    FAIL() << "expected Polygon or MultiPolygon WKB, got type " << geom_type;
  }
  ASSERT_EQ(off, wkb.size());
}

void assert_geoarrow_wkb_field(const std::shared_ptr<arrow::Field>& field) {
  ASSERT_EQ(field->type()->id(), arrow::Type::BINARY);
  const auto& metadata = field->metadata();
  ASSERT_TRUE(metadata != nullptr);
  auto ext_name = metadata->Get("ARROW:extension:name");
  ASSERT_TRUE(ext_name.ok());
  ASSERT_EQ(ext_name.ValueOrDie(), "geoarrow.wkb");
}

}  // namespace

TEST_F(ArrowIpcBasic, GeoWkb) {
  run_ddl_statement("DROP TABLE IF EXISTS geo_wkb_test;");
  run_ddl_statement(R"(
    CREATE TABLE geo_wkb_test(
        id INT,
        pt GEOMETRY(POINT, 4326) ENCODING NONE,
        mp GEOMETRY(MULTIPOLYGON, 4326) ENCODING NONE);
  )");
  run_ddl_statement(
      "INSERT INTO geo_wkb_test VALUES "
      "(1, 'POINT(1 2)', 'MULTIPOLYGON(((0 0,4 0,4 4,0 4,0 0)))');");
  run_ddl_statement("INSERT INTO geo_wkb_test VALUES (2, NULL, NULL);");

  auto data_frame = execute_arrow_ipc(
      "SELECT id, pt, mp FROM geo_wkb_test ORDER BY id;",
      ExecutorDeviceType::CPU,
      0,
      -1,
      TArrowTransport::type::WIRE);
  auto df =
      ArrowOutput(data_frame, ExecutorDeviceType::CPU, TArrowTransport::type::WIRE);

  ASSERT_EQ(df.schema->num_fields(), 3);
  ASSERT_EQ(df.schema->field(0)->type()->id(), arrow::Type::INT32);

  // Geo columns are binary WKB tagged with the geoarrow.wkb extension.
  assert_geoarrow_wkb_field(df.schema->field(1));
  assert_geoarrow_wkb_field(df.schema->field(2));

  const auto& pt_col =
      static_cast<const arrow::BinaryArray&>(*df.record_batch->column(1));
  const auto& mp_col =
      static_cast<const arrow::BinaryArray&>(*df.record_batch->column(2));

  // ENCODING NONE stores doubles exactly, so the encoded bytes are
  // comparable to a reference WKB serialization.
  ASSERT_FALSE(pt_col.IsNull(0));
  ASSERT_EQ(pt_col.GetString(0), make_wkb_point(1.0, 2.0));
  ASSERT_TRUE(pt_col.IsNull(1));
  ASSERT_TRUE(mp_col.IsNull(1));

  // Rings must be closed even though storage may omit the closing point.
  ASSERT_FALSE(mp_col.IsNull(0));
  assert_wkb_rings_closed(mp_col.GetString(0));
}

TEST_F(ArrowIpcBasic, GeoWkbBinaryLoad) {
  run_ddl_statement("DROP TABLE IF EXISTS geo_wkb_load;");
  run_ddl_statement(R"(
    CREATE TABLE geo_wkb_load(
        id INT,
        pt GEOMETRY(POINT, 4326) ENCODING NONE);
  )");

  // Build a batch with a binary column of raw WKB bytes.
  arrow::Int32Builder id_builder;
  ARROW_THROW_NOT_OK(id_builder.Append(10));
  ARROW_THROW_NOT_OK(id_builder.Append(11));
  std::shared_ptr<arrow::Array> id_arr;
  ARROW_THROW_NOT_OK(id_builder.Finish(&id_arr));

  const std::string wkb_point = make_wkb_point(7.5, 8.5);
  arrow::BinaryBuilder pt_builder;
  ARROW_THROW_NOT_OK(
      pt_builder.Append(reinterpret_cast<const uint8_t*>(wkb_point.data()),
                        wkb_point.size()));
  ARROW_THROW_NOT_OK(pt_builder.AppendNull());  // empty entry -> SQL NULL
  std::shared_ptr<arrow::Array> pt_arr;
  ARROW_THROW_NOT_OK(pt_builder.Finish(&pt_arr));

  auto schema =
      arrow::schema({arrow::field("id", arrow::int32()),
                     arrow::field("pt", arrow::binary(), /*nullable=*/true)});
  auto batch = arrow::RecordBatch::Make(schema, 2, {id_arr, pt_arr});

  std::shared_ptr<arrow::io::BufferOutputStream> sink;
  ARROW_ASSIGN_OR_THROW(sink, arrow::io::BufferOutputStream::Create());
  std::shared_ptr<arrow::ipc::RecordBatchWriter> writer;
  ARROW_ASSIGN_OR_THROW(writer,
                        arrow::ipc::MakeStreamWriter(sink.get(), schema));
  ARROW_THROW_NOT_OK(writer->WriteRecordBatch(*batch));
  ARROW_THROW_NOT_OK(writer->Close());
  std::shared_ptr<arrow::Buffer> stream_buf;
  ARROW_ASSIGN_OR_THROW(stream_buf, sink->Finish());

  g_client->load_table_binary_arrow(
      g_session_id,
      "geo_wkb_load",
      std::string(reinterpret_cast<const char*>(stream_buf->data()),
                  stream_buf->size()),
      false);

  // The loaded geometry round-trips back through the WKB result path.
  auto data_frame = execute_arrow_ipc("SELECT pt FROM geo_wkb_load ORDER BY id;",
                                      ExecutorDeviceType::CPU,
                                      0,
                                      -1,
                                      TArrowTransport::type::WIRE);
  auto df =
      ArrowOutput(data_frame, ExecutorDeviceType::CPU, TArrowTransport::type::WIRE);
  assert_geoarrow_wkb_field(df.schema->field(0));
  const auto& read_back =
      static_cast<const arrow::BinaryArray&>(*df.record_batch->column(0));
  ASSERT_EQ(read_back.length(), 2);
  ASSERT_FALSE(read_back.IsNull(0));
  ASSERT_EQ(read_back.GetString(0), wkb_point);
  ASSERT_TRUE(read_back.IsNull(1));
}

namespace {

// --- recursive WKB parser (little-endian, types 1-6) -----------------

struct WkbGeom {
  uint32_t type = 0;
  std::vector<double> coords;  // leaf geoms: flat x,y pairs
  std::vector<WkbGeom> parts;  // container geoms: rings or members
};

WkbGeom parse_wkb_geom(const std::string& wkb, size_t& off) {
  auto read_u32 = [&]() {
    uint32_t v;
    std::memcpy(&v, wkb.data() + off, 4);
    off += 4;
    return v;
  };
  auto read_f64 = [&]() {
    double v;
    std::memcpy(&v, wkb.data() + off, 8);
    off += 8;
    return v;
  };
  EXPECT_EQ(wkb[off], '\x01') << "expected little-endian WKB";
  off += 1;
  WkbGeom g;
  g.type = read_u32();
  auto read_points = [&](WkbGeom& into, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
      into.coords.push_back(read_f64());
      into.coords.push_back(read_f64());
    }
  };
  switch (g.type) {
    case 1:  // wkbPoint
      read_points(g, 1);
      break;
    case 2: {  // wkbLineString
      read_points(g, read_u32());
      break;
    }
    case 3: {  // wkbPolygon: parts are rings (type 0 pseudo-members)
      const uint32_t num_rings = read_u32();
      for (uint32_t r = 0; r < num_rings; ++r) {
        WkbGeom ring;
        read_points(ring, read_u32());
        g.parts.push_back(ring);
      }
      break;
    }
    case 4:  // wkbMultiPoint
    case 5:  // wkbMultiLineString
    case 6: {  // wkbMultiPolygon
      const uint32_t n = read_u32();
      for (uint32_t i = 0; i < n; ++i) {
        g.parts.push_back(parse_wkb_geom(wkb, off));
      }
      break;
    }
    default:
      ADD_FAILURE() << "unsupported WKB geometry type " << g.type;
      break;
  }
  return g;
}

WkbGeom parse_wkb(const std::string& wkb) {
  size_t off = 0;
  auto g = parse_wkb_geom(wkb, off);
  EXPECT_EQ(off, wkb.size()) << "trailing bytes after WKB geometry";
  return g;
}

void assert_ring_closed(const WkbGeom& ring) {
  ASSERT_GE(ring.coords.size(), 8u) << "LinearRing with fewer than 4 points";
  const size_t n = ring.coords.size();
  EXPECT_EQ(ring.coords[0], ring.coords[n - 2]);
  EXPECT_EQ(ring.coords[1], ring.coords[n - 1]);
}


// Compare rings modulo orientation and starting vertex: storage may
// normalize ring winding (e.g. interior rings are emitted reversed
// relative to the input WKT/WKB), so vertex order is not significant.
std::vector<double> canonical_ring(const std::vector<double>& coords) {
  std::vector<std::pair<double, double>> pts;
  for (size_t i = 0; i + 1 < coords.size(); i += 2) {
    pts.emplace_back(coords[i], coords[i + 1]);
  }
  if (pts.size() >= 2 && pts.front() == pts.back()) {
    pts.pop_back();  // drop the duplicated closing point
  }
  auto rotate_to_min = [](std::vector<std::pair<double, double>> p) {
    std::rotate(p.begin(), std::min_element(p.begin(), p.end()), p.end());
    return p;
  };
  auto flat = [](const std::vector<std::pair<double, double>>& p) {
    std::vector<double> out;
    for (const auto& q : p) {
      out.push_back(q.first);
      out.push_back(q.second);
    }
    return out;
  };
  const auto fwd = flat(rotate_to_min(pts));
  std::reverse(pts.begin(), pts.end());
  const auto rev = flat(rotate_to_min(pts));
  return std::min(fwd, rev);
}

// A ring equals the expected (closed or unclosed) point sequence up to
// storage winding/rotation normalization.
void expect_ring_eq(const WkbGeom& ring,
                    const std::vector<double>& expected) {
  assert_ring_closed(ring);
  EXPECT_EQ(canonical_ring(ring.coords), canonical_ring(expected));
}

// --- WKB writer helpers (little-endian, for the load direction) -------

void wkb_u32(std::string& wkb, uint32_t v) {
  wkb.append(reinterpret_cast<const char*>(&v), 4);
}

void wkb_f64(std::string& wkb, double v) {
  wkb.append(reinterpret_cast<const char*>(&v), 8);
}

void wkb_header(std::string& wkb, uint32_t type) {
  wkb.push_back('\x01');
  wkb_u32(wkb, type);
}

std::string make_wkb_linestring(const std::vector<double>& coords) {
  std::string wkb;
  wkb_header(wkb, 2);
  wkb_u32(wkb, static_cast<uint32_t>(coords.size() / 2));
  for (double c : coords) {
    wkb_f64(wkb, c);
  }
  return wkb;
}

std::string make_wkb_multipoint(
    const std::vector<std::vector<double>>& points) {
  std::string wkb;
  wkb_header(wkb, 4);
  wkb_u32(wkb, static_cast<uint32_t>(points.size()));
  for (const auto& p : points) {
    wkb += make_wkb_point(p[0], p[1]);
  }
  return wkb;
}

std::string make_wkb_multilinestring(
    const std::vector<std::vector<double>>& lines) {
  std::string wkb;
  wkb_header(wkb, 5);
  wkb_u32(wkb, static_cast<uint32_t>(lines.size()));
  for (const auto& l : lines) {
    wkb += make_wkb_linestring(l);
  }
  return wkb;
}

std::string make_wkb_polygon(
    const std::vector<std::vector<double>>& rings) {
  std::string wkb;
  wkb_header(wkb, 3);
  wkb_u32(wkb, static_cast<uint32_t>(rings.size()));
  for (const auto& r : rings) {
    wkb_u32(wkb, static_cast<uint32_t>(r.size() / 2));
    for (double c : r) {
      wkb_f64(wkb, c);
    }
  }
  return wkb;
}

std::string make_wkb_multipolygon(
    const std::vector<std::vector<std::vector<double>>>& polys) {
  std::string wkb;
  wkb_header(wkb, 6);
  wkb_u32(wkb, static_cast<uint32_t>(polys.size()));
  for (const auto& p : polys) {
    wkb += make_wkb_polygon(p);
  }
  return wkb;
}

std::string make_geo_wkb_table_ddl(const std::string& table) {
  return "CREATE TABLE " + table +
         " (id INT,"
         " pt GEOMETRY(POINT, 4326) ENCODING NONE,"
         " mpt GEOMETRY(MULTIPOINT, 4326) ENCODING NONE,"
         " ls GEOMETRY(LINESTRING, 4326) ENCODING NONE,"
         " mls GEOMETRY(MULTILINESTRING, 4326) ENCODING NONE,"
         " pg GEOMETRY(POLYGON, 4326) ENCODING NONE,"
         " mp GEOMETRY(MULTIPOLYGON, 4326) ENCODING NONE);";
}

// Per-column structure assertions shared by the query-side and
// load-side all-types tests. Columns 1..6 of the batch are the geo
// columns in CREATE TABLE order; row 0 carries data, row 1 is NULL.
void check_all_geo_columns(const arrow::RecordBatch& batch) {
  auto col = [&](int i) {
    return std::static_pointer_cast<arrow::BinaryArray>(batch.column(i));
  };
  for (int i = 1; i <= 6; ++i) {
    ASSERT_TRUE(col(i)->IsNull(1)) << "column " << i << " row 1 not NULL";
  }

  // POINT
  EXPECT_EQ(col(1)->GetString(0), make_wkb_point(1.0, 2.0));

  // MULTIPOINT
  {
    const auto g = parse_wkb(col(2)->GetString(0));
    ASSERT_EQ(g.type, 4u);
    ASSERT_EQ(g.parts.size(), 2u);
    EXPECT_EQ(g.parts[0].type, 1u);
    EXPECT_EQ(g.parts[0].coords, std::vector<double>({1, 2}));
    EXPECT_EQ(g.parts[1].coords, std::vector<double>({3, 4}));
  }

  // LINESTRING
  {
    const auto g = parse_wkb(col(3)->GetString(0));
    ASSERT_EQ(g.type, 2u);
    EXPECT_EQ(g.coords, std::vector<double>({0, 0, 1, 1, 2, 0}));
  }

  // MULTILINESTRING
  {
    const auto g = parse_wkb(col(4)->GetString(0));
    ASSERT_EQ(g.type, 5u);
    ASSERT_EQ(g.parts.size(), 2u);
    EXPECT_EQ(g.parts[0].type, 2u);
    EXPECT_EQ(g.parts[0].coords, std::vector<double>({0, 0, 1, 1}));
    EXPECT_EQ(g.parts[1].coords, std::vector<double>({2, 2, 3, 3, 4, 4}));
  }

  // POLYGON with an interior ring — every ring closed
  {
    const auto g = parse_wkb(col(5)->GetString(0));
    ASSERT_EQ(g.type, 3u);
    ASSERT_EQ(g.parts.size(), 2u);
    expect_ring_eq(g.parts[0], {0, 0, 10, 0, 10, 10, 0, 10, 0, 0});
    expect_ring_eq(g.parts[1], {1, 1, 2, 1, 2, 2, 1, 1});
  }

  // MULTIPOLYGON — nested structure, every ring closed
  {
    const auto g = parse_wkb(col(6)->GetString(0));
    ASSERT_EQ(g.type, 6u);
    ASSERT_EQ(g.parts.size(), 2u);
    ASSERT_EQ(g.parts[0].type, 3u);
    ASSERT_EQ(g.parts[0].parts.size(), 1u);
    expect_ring_eq(g.parts[0].parts[0], {0, 0, 4, 0, 4, 4, 0, 4, 0, 0});
    ASSERT_EQ(g.parts[1].type, 3u);
    ASSERT_EQ(g.parts[1].parts.size(), 1u);
    expect_ring_eq(
        g.parts[1].parts[0], {10, 10, 14, 10, 14, 14, 10, 10});
  }
}

}  // namespace

TEST_F(ArrowIpcBasic, GeoWkbAllTypes) {
  run_ddl_statement("DROP TABLE IF EXISTS geo_wkb_all;");
  run_ddl_statement(make_geo_wkb_table_ddl("geo_wkb_all"));
  run_ddl_statement(
      "INSERT INTO geo_wkb_all VALUES (1, "
      "'POINT(1 2)', "
      "'MULTIPOINT((1 2),(3 4))', "
      "'LINESTRING(0 0,1 1,2 0)', "
      "'MULTILINESTRING((0 0,1 1),(2 2,3 3,4 4))', "
      "'POLYGON((0 0,10 0,10 10,0 10,0 0),(1 1,2 1,2 2,1 1))', "
      "'MULTIPOLYGON(((0 0,4 0,4 4,0 4,0 0)),((10 10,14 10,14 14,10 10)))');");
  run_ddl_statement(
      "INSERT INTO geo_wkb_all VALUES (2, NULL, NULL, NULL, NULL, NULL, NULL);");

  auto data_frame = execute_arrow_ipc("SELECT * FROM geo_wkb_all ORDER BY id;",
                                      ExecutorDeviceType::CPU,
                                      0,
                                      -1,
                                      TArrowTransport::type::WIRE);
  auto df =
      ArrowOutput(data_frame, ExecutorDeviceType::CPU, TArrowTransport::type::WIRE);

  ASSERT_EQ(df.schema->num_fields(), 7);
  ASSERT_EQ(df.schema->field(0)->type()->id(), arrow::Type::INT32);
  for (int i = 1; i <= 6; ++i) {
    assert_geoarrow_wkb_field(df.schema->field(i));
  }
  ASSERT_EQ(df.record_batch->num_rows(), 2);
  check_all_geo_columns(*df.record_batch);
}

TEST_F(ArrowIpcBasic, GeoWkbGpu) {
  const size_t device_id = 0;
  if (g_cpu_only) {
    LOG(ERROR) << "Test not valid in CPU mode.";
    return;
  }
  run_ddl_statement("DROP TABLE IF EXISTS geo_wkb_all;");
  run_ddl_statement(make_geo_wkb_table_ddl("geo_wkb_all"));
  run_ddl_statement(
      "INSERT INTO geo_wkb_all VALUES (1, "
      "'POINT(1 2)', "
      "'MULTIPOINT((1 2),(3 4))', "
      "'LINESTRING(0 0,1 1,2 0)', "
      "'MULTILINESTRING((0 0,1 1),(2 2,3 3,4 4))', "
      "'POLYGON((0 0,10 0,10 10,0 10,0 0),(1 1,2 1,2 2,1 1))', "
      "'MULTIPOLYGON(((0 0,4 0,4 4,0 4,0 0)),((10 10,14 10,14 14,10 10)))');");
  run_ddl_statement(
      "INSERT INTO geo_wkb_all VALUES (2, NULL, NULL, NULL, NULL, NULL, NULL);");

  // Geo columns are forced lazy and decode on host through the row-fetch
  // path even when the query result set is device-resident. WIRE transport
  // is used so the test does not require a client-side CUDA context on
  // shared-memory-constrained hosts.
  auto data_frame = execute_arrow_ipc("SELECT * FROM geo_wkb_all ORDER BY id;",
                                      ExecutorDeviceType::GPU,
                                      device_id,
                                      -1,
                                      TArrowTransport::type::WIRE);
  auto df =
      ArrowOutput(data_frame, ExecutorDeviceType::CPU, TArrowTransport::type::WIRE);

  ASSERT_EQ(df.schema->num_fields(), 7);
  for (int i = 1; i <= 6; ++i) {
    assert_geoarrow_wkb_field(df.schema->field(i));
  }
  ASSERT_EQ(df.record_batch->num_rows(), 2);
  check_all_geo_columns(*df.record_batch);
}

TEST_F(ArrowIpcBasic, GeoWkbBinaryLoadAllTypes) {
  run_ddl_statement("DROP TABLE IF EXISTS geo_wkb_load_all;");
  run_ddl_statement(make_geo_wkb_table_ddl("geo_wkb_load_all"));

  const std::vector<std::string> wkbs = {
      make_wkb_point(1.0, 2.0),
      make_wkb_multipoint({{1, 2}, {3, 4}}),
      make_wkb_linestring({0, 0, 1, 1, 2, 0}),
      make_wkb_multilinestring({{0, 0, 1, 1}, {2, 2, 3, 3, 4, 4}}),
      make_wkb_polygon(
          {{0, 0, 10, 0, 10, 10, 0, 10, 0, 0}, {1, 1, 2, 1, 2, 2, 1, 1}}),
      make_wkb_multipolygon({{{0, 0, 4, 0, 4, 4, 0, 4, 0, 0}},
                             {{10, 10, 14, 10, 14, 14, 10, 10}}}),
  };

  arrow::Int32Builder id_builder;
  ARROW_THROW_NOT_OK(id_builder.Append(1));
  ARROW_THROW_NOT_OK(id_builder.Append(2));
  std::shared_ptr<arrow::Array> id_arr;
  ARROW_THROW_NOT_OK(id_builder.Finish(&id_arr));

  std::vector<std::shared_ptr<arrow::Field>> fields = {
      arrow::field("id", arrow::int32())};
  std::vector<std::shared_ptr<arrow::Array>> columns = {id_arr};
  const char* names[] = {"pt", "mpt", "ls", "mls", "pg", "mp"};
  for (int i = 0; i < 6; ++i) {
    arrow::BinaryBuilder builder;
    ARROW_THROW_NOT_OK(builder.Append(
        reinterpret_cast<const uint8_t*>(wkbs[i].data()), wkbs[i].size()));
    ARROW_THROW_NOT_OK(builder.AppendNull());  // row 1: SQL NULL
    std::shared_ptr<arrow::Array> arr;
    ARROW_THROW_NOT_OK(builder.Finish(&arr));
    fields.push_back(
        arrow::field(names[i], arrow::binary(), /*nullable=*/true));
    columns.push_back(arr);
  }
  auto schema = arrow::schema(fields);
  auto batch = arrow::RecordBatch::Make(schema, 2, columns);

  std::shared_ptr<arrow::io::BufferOutputStream> sink;
  ARROW_ASSIGN_OR_THROW(sink, arrow::io::BufferOutputStream::Create());
  std::shared_ptr<arrow::ipc::RecordBatchWriter> writer;
  ARROW_ASSIGN_OR_THROW(writer,
                        arrow::ipc::MakeStreamWriter(sink.get(), schema));
  ARROW_THROW_NOT_OK(writer->WriteRecordBatch(*batch));
  ARROW_THROW_NOT_OK(writer->Close());
  std::shared_ptr<arrow::Buffer> stream_buf;
  ARROW_ASSIGN_OR_THROW(stream_buf, sink->Finish());

  g_client->load_table_binary_arrow(
      g_session_id,
      "geo_wkb_load_all",
      std::string(reinterpret_cast<const char*>(stream_buf->data()),
                  stream_buf->size()),
      false);

  // The loaded geometries round-trip back through the WKB result path
  // with the same structure asserted in GeoWkbAllTypes.
  auto data_frame =
      execute_arrow_ipc("SELECT * FROM geo_wkb_load_all ORDER BY id;",
                        ExecutorDeviceType::CPU,
                        0,
                        -1,
                        TArrowTransport::type::WIRE);
  auto df =
      ArrowOutput(data_frame, ExecutorDeviceType::CPU, TArrowTransport::type::WIRE);
  for (int i = 1; i <= 6; ++i) {
    assert_geoarrow_wkb_field(df.schema->field(i));
  }
  check_all_geo_columns(*df.record_batch);
}

int main(int argc, char* argv[]) {
  int err = 0;
  TestHelpers::init_logger_stderr_only(argc, argv);

  namespace po = boost::program_options;

  try {
    testing::InitGoogleTest(&argc, argv);

    std::string host = "localhost";
    int port = 6274;
    std::string cert = "";

    std::string user = "admin";
    std::string pwd = "HyperInteractive";
    std::string db = shared::kDefaultDbName;

    po::options_description desc("Options");

    desc.add_options()(
        "host",
        po::value<std::string>(&host)->default_value(host)->implicit_value(host),
        "hostname of target server");
    desc.add_options()("port",
                       po::value<int>(&port)->default_value(port)->implicit_value(port),
                       "tcp port of target server");
    desc.add_options()(
        "cert",
        po::value<std::string>(&cert)->default_value(cert)->implicit_value(cert),
        "tls/ssl certificate to use for contacting target server");
    desc.add_options()(
        "user",
        po::value<std::string>(&user)->default_value(user)->implicit_value(user),
        "user name to connect as");
    desc.add_options()(
        "pwd",
        po::value<std::string>(&pwd)->default_value(pwd)->implicit_value(pwd),
        "password to connect with");
    desc.add_options()("db",
                       po::value<std::string>(&db)->default_value(db)->implicit_value(db),
                       "db to connect to");
    desc.add_options()(
        "cpu-only",
        po::value<bool>(&g_cpu_only)->default_value(g_cpu_only)->implicit_value(true),
        "Only run CPU tests.");
    desc.add_options()("test-help",
                       "Print all Arrow IPC Integration Test specific options (for gtest "
                       "options use `--help`).");

    po::variables_map vm;
    po::store(po::command_line_parser(argc, argv).options(desc).run(), vm);
    po::notify(vm);

    if (vm.count("test-help")) {
      std::cout << "Usage: ArrowIpcIntegrationTest" << std::endl << std::endl;
      std::cout << desc << std::endl;
      return 0;
    }

    std::shared_ptr<ThriftClientConnection> conn_mgr;
    conn_mgr = std::make_shared<ThriftClientConnection>();

    auto transport = conn_mgr->open_buffered_client_transport(host, port, cert);
    transport->open();
    auto protocol = std::make_shared<TBinaryProtocol>(transport);
    g_client = std::make_shared<HeavyClient>(protocol);

    g_client->connect(g_session_id, user, pwd, db);

    err = RUN_ALL_TESTS();
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
    err = -1;
  }
  return err;
}
