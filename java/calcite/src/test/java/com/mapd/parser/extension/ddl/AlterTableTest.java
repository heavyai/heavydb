/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.parser.extension.ddl;

import static org.junit.Assert.assertEquals;

import com.google.gson.JsonObject;

import org.junit.Test;

import ai.heavy.thrift.calciteserver.TPlanResult;

public class AlterTableTest extends DDLTest {
  public AlterTableTest() {
    resourceDirPath = AlterTableTest.class.getClassLoader().getResource("").getPath();
    jsonTestDir = "table";
  }

  @Test
  public void AlterTableAlterColumn() throws Exception {
    final JsonObject expectedJsonObject =
            getJsonFromFile("alter_table_alter_column.json");
    final TPlanResult result = processDdlCommand(
            "ALTER TABLE test ALTER COLUMN a TYPE decimal(5,2) NULL, ALTER COLUMN b SET DATA TYPE TEXT NOT NULL ENCODING DICT(32);");
    final JsonObject actualJsonObject =
            gson.fromJson(result.plan_result, JsonObject.class);

    assertEquals(expectedJsonObject, actualJsonObject);
  }

  @Test
  public void setTableOptionWithOrWithoutParentheses() throws Exception {
    assertSetOption("storage_metadata", "'SIDECAR_ONLY'", "SIDECAR_ONLY");
    assertSetOption("storage_compression", "'SNAPPY'", "SNAPPY");
    assertSetOption("max_rollback_epochs", "0", "0");
  }

  @Test
  public void preserveAllSetOptionsForNativeValidation() throws Exception {
    assertSetOptions("storage_metadata", "PAGES");
    assertSetOptions("storage_compression", "NONE");
  }

  private void assertSetOptions(String name, String value) throws Exception {
    final String sql = "ALTER TABLE test SET (" + name + "='" + value + "', max_rows=10);";
    final JsonObject ddl =
            gson.fromJson(processDdlCommand(sql).plan_result, JsonObject.class);
    final JsonObject expected = new JsonObject();
    expected.addProperty(name, value);
    expected.addProperty("max_rows", "10");
    assertEquals(expected, ddl.getAsJsonObject("payload").getAsJsonObject("options"));
  }

  private void assertSetOption(String name, String literal, String expected)
          throws Exception {
    final String assignment = name + " = " + literal;
    final String prefix = "ALTER TABLE test SET ";
    final JsonObject legacy = gson.fromJson(
            processDdlCommand(prefix + assignment + ";").plan_result, JsonObject.class);
    final JsonObject parenthesized =
            gson.fromJson(processDdlCommand(prefix + "(" + assignment + ");").plan_result,
                    JsonObject.class);
    assertEquals(legacy, parenthesized);
    final JsonObject payload = parenthesized.getAsJsonObject("payload");
    assertEquals("ALTER_TABLE", payload.get("command").getAsString());
    assertEquals("ALTER_OPTIONS", payload.get("alterType").getAsString());
    assertEquals("test", payload.get("tableName").getAsString());
    final JsonObject options = new JsonObject();
    options.addProperty(name, expected);
    assertEquals(options, payload.getAsJsonObject("options"));
  }
}
