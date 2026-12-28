/*
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "TestHelpers.h"

#include "Shared/funcannotations.h"
#include "Shared/scope.h"
#include "Shared/thread_count.h"
#include "StringDictionary/StringDictionaryProxy.h"

#include <boost/lexical_cast.hpp>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "StringOps/StringOps.h"
#include "Utils/StringLike.h"

#ifndef BASE_PATH1
#define BASE_PATH1 "./tmp/dict1"
#endif

#ifndef BASE_PATH2
#define BASE_PATH2 "./tmp/dict2"
#endif

extern bool g_cache_string_hash;
int g_op_count{250000};
extern int64_t g_llm_transform_max_num_unique_value;

size_t get_num_digits(size_t num) {
  size_t digits = 0;
  do {
    num /= 10;
    digits++;
  } while (num != 0);
  return digits;
}

std::string left_zero_pad(const size_t num, const size_t num_digits) {
  std::stringstream leading_zeroer;
  leading_zeroer << std::setw(num_digits) << std::setfill('0') << num;
  return leading_zeroer.str();
}

class StringDictionaryTest : public TestHelpers::TbbPrivateServerKiller {};
class StringDictionaryProxyTest : public TestHelpers::TbbPrivateServerKiller {};

TEST_F(StringDictionaryTest, AddAndGet) {
  const DictRef dict_ref(-1, 1);
  StringDictionary string_dict(dict_ref, BASE_PATH1, false, false, g_cache_string_hash);
  auto id1 = string_dict.getOrAdd("foo bar");
  auto id2 = string_dict.getOrAdd("foo bar");
  ASSERT_EQ(id1, id2);
  ASSERT_EQ(0, id1);
  auto id3 = string_dict.getOrAdd("baz");
  ASSERT_EQ(1, id3);
  auto id4 = string_dict.getIdOfString(std::string_view("foo bar"));
  ASSERT_EQ(id1, id4);
  ASSERT_EQ("foo bar", string_dict.getString(id4));
  auto id5 = string_dict.getIdOfString(std::string("foo bar"));
  ASSERT_EQ(id1, id5);
  ASSERT_EQ("foo bar", string_dict.getString(id5));
}

TEST_F(StringDictionaryTest, Recover) {
  const DictRef dict_ref(-1, 1);
  StringDictionary string_dict(dict_ref, BASE_PATH1, false, true, g_cache_string_hash);
  auto id1 = string_dict.getOrAdd("baz");
  ASSERT_EQ(1, id1);
  auto id2 = string_dict.getOrAdd("baz");
  ASSERT_EQ(1, id2);
  auto id3 = string_dict.getOrAdd("foo bar");
  ASSERT_EQ(0, id3);
  auto id4 = string_dict.getOrAdd("fizzbuzz");
  ASSERT_EQ(2, id4);
  ASSERT_EQ("baz", string_dict.getString(id2));
  ASSERT_EQ("foo bar", string_dict.getString(id3));
  ASSERT_EQ("fizzbuzz", string_dict.getString(id4));
}

TEST_F(StringDictionaryTest, HandleEmpty) {
  const DictRef dict_ref(-1, 1);
  StringDictionary string_dict(dict_ref, BASE_PATH1, false, false, g_cache_string_hash);
  auto id1 = string_dict.getOrAdd("");
  auto id2 = string_dict.getOrAdd("");
  ASSERT_EQ(id1, id2);
  ASSERT_EQ(std::numeric_limits<int32_t>::min(), id1);
}

TEST_F(StringDictionaryTest, LikeCacheSharesResultsPerGeneration) {
  const DictRef dict_ref(-1, 100);
  StringDictionary string_dict(dict_ref, "", true, false, g_cache_string_hash);
  EXPECT_EQ(0, string_dict.getOrAdd("alpha"));
  EXPECT_EQ(1, string_dict.getOrAdd("beta"));

  const auto generation_one =
      string_dict.getLikeShared<int64_t>("%a%", false, false, '\\', 1);
  ASSERT_EQ(1u, generation_one->size());
  EXPECT_EQ(0, generation_one->front());

  const auto generation_two =
      string_dict.getLikeShared<int64_t>("%a%", false, false, '\\', 2);
  ASSERT_EQ(2u, generation_two->size());
  EXPECT_EQ((std::vector<int64_t>{0, 1}), *generation_two);
  EXPECT_EQ(generation_two,
            string_dict.getLikeShared<int64_t>("%a%", false, false, '\\', 2));
}

TEST_F(StringDictionaryProxyTest, PatternCachesRespectVisibleGeneration) {
  ScopeGuard restore_threads = [old = g_cpu_threads_override] {
    g_cpu_threads_override = old;
  };
  g_cpu_threads_override = 2;
  const DictRef key(-1, 108);
  auto dictionary =
      std::make_shared<StringDictionary>(key, "", true, false, g_cache_string_hash);
  ASSERT_EQ(0, dictionary->getOrAdd("alpha"));
  ASSERT_EQ(1, dictionary->getOrAdd("beta"));
  StringDictionaryProxy one(dictionary, key, 1);
  StringDictionaryProxy two(dictionary, key, 2);
  // Different spellings give each traversal its own cold pattern cache.
  for (bool smaller_first : {true, false}) {
    const std::string like_pattern = smaller_first ? "%a%" : "%a";
    const std::string regex_pattern = smaller_first ? ".*a.*" : ".*a";
    for (const auto* proxy : {smaller_first ? &one : &two,
                              smaller_first ? &two : &one,
                              smaller_first ? &one : &two}) {
      const std::vector<int32_t> expected =
          proxy == &one ? std::vector<int32_t>{0} : std::vector<int32_t>{0, 1};
      auto ids32 = proxy->getLike<int32_t>(like_pattern, false, false, '\\');
      auto ids64 = proxy->getLike<int64_t>(like_pattern, false, false, '\\');
      auto regex_ids = proxy->getRegexpLike(regex_pattern, '\\');
      std::sort(ids32.begin(), ids32.end());
      std::sort(ids64.begin(), ids64.end());
      std::sort(regex_ids.begin(), regex_ids.end());
      EXPECT_EQ(expected, ids32);
      EXPECT_EQ(std::vector<int64_t>(expected.begin(), expected.end()), ids64);
      EXPECT_EQ(expected, regex_ids) << "visible=" << proxy->storageEntryCount();
    }
  }
}

TEST_F(StringDictionaryTest, PercentLiteralLikeMatchesCanonicalMatcher) {
  ScopeGuard restore_test_state = [original_flag =
                                       g_enable_lazy_string_dictionary_hash_recovery,
                                   original_thread_override = g_cpu_threads_override] {
    g_enable_lazy_string_dictionary_hash_recovery = original_flag;
    g_cpu_threads_override = original_thread_override;
  };
  // This test checks matcher equivalence, not host-wide scaling. Keep the scan
  // parallel without creating hundreds of workers for each tiny test dictionary.
  g_cpu_threads_override = 8;
  const DictRef baseline_dict_ref(-1, 103);
  const DictRef optimized_dict_ref(-1, 104);
  StringDictionary baseline_dict(baseline_dict_ref, "", true, false, g_cache_string_hash);
  StringDictionary optimized_dict(
      optimized_dict_ref, "", true, false, g_cache_string_hash);
  std::vector<std::string> strings{"special requests",
                                   "special pending requests",
                                   "SPECIAL PENDING REQUESTS",
                                   "xxspecialyyrequestszz",
                                   "specialrequests",
                                   "requests special",
                                   "special",
                                   "requests",
                                   "abcabc",
                                   "ababa",
                                   "100% done",
                                   "[abc]"};
  const auto append_words = [](std::vector<std::string>& words,
                               const std::string_view alphabet,
                               const size_t max_length,
                               const bool include_empty) {
    if (include_empty) {
      words.emplace_back();
    }
    size_t word_count = 1;
    for (size_t length = 1; length <= max_length; ++length) {
      word_count *= alphabet.size();
      for (size_t encoded_word = 0; encoded_word < word_count; ++encoded_word) {
        std::string word(length, alphabet.front());
        auto remainder = encoded_word;
        for (auto& character : word) {
          character = alphabet[remainder % alphabet.size()];
          remainder /= alphabet.size();
        }
        words.emplace_back(std::move(word));
      }
    }
  };
  append_words(strings, "ab%", 4, false);
  for (const auto& str : strings) {
    baseline_dict.getOrAdd(str);
    optimized_dict.getOrAdd(str);
  }

  std::vector<std::string> patterns{"",
                                    "%",
                                    "%%",
                                    "special",
                                    "special%",
                                    "%requests",
                                    "%special%requests%",
                                    "abc%abc",
                                    "%aba%aba",
                                    "%100\\%%",
                                    "%x_z%",
                                    "%[ab]%"};
  append_words(patterns, "ab%", 5, true);
  for (const bool icase : {false, true}) {
    for (const bool is_simple : {false, true}) {
      const auto canonical_matcher = icase
                                         ? is_simple ? string_ilike_simple : string_ilike
                                     : is_simple ? string_like_simple
                                                 : string_like;
      for (const auto& pattern : patterns) {
        std::vector<int32_t> expected_ids;
        for (size_t string_id = 0; string_id < strings.size(); ++string_id) {
          const auto& str = strings[string_id];
          if (canonical_matcher(str.data(),
                                static_cast<int32_t>(str.size()),
                                pattern.data(),
                                static_cast<int32_t>(pattern.size()),
                                '\\')) {
            expected_ids.push_back(static_cast<int32_t>(string_id));
          }
        }
        g_enable_lazy_string_dictionary_hash_recovery = false;
        EXPECT_EQ(expected_ids,
                  baseline_dict.getLike<int32_t>(
                      pattern, icase, is_simple, '\\', strings.size()))
            << "baseline pattern: " << pattern << ", icase: " << icase
            << ", simple: " << is_simple;
        g_enable_lazy_string_dictionary_hash_recovery = true;
        EXPECT_EQ(expected_ids,
                  optimized_dict.getLike<int32_t>(
                      pattern, icase, is_simple, '\\', strings.size()))
            << "optimized pattern: " << pattern << ", icase: " << icase
            << ", simple: " << is_simple;
      }
    }
  }
}

TEST_F(StringDictionaryTest, SubstringViewEvaluationMatchesOwnedEvaluation) {
  struct SubstringCase {
    int64_t start;
    int64_t length;
  };
  const std::string input{"abcdef"};
  for (const auto [start_value, length_value] :
       std::vector<SubstringCase>{{1, 2}, {0, 2}, {-2, 2}, {10, 2}, {-10, 2}, {3, 0}}) {
    Datum start;
    start.bigintval = start_value;
    Datum length;
    length.bigintval = length_value;
    const StringOps_Namespace::StringOps substring_op({StringOps_Namespace::StringOpInfo(
        SqlStringOpKind::SUBSTRING,
        SQLTypeInfo(kTEXT),
        {{1, {kBIGINT, start}}, {2, {kBIGINT, length}}})});

    std::string view_storage;
    const auto view_result = substring_op.evalViewOrCopy(input, view_storage);
    EXPECT_EQ(substring_op(input), std::string(view_result.value_or("")))
        << "start: " << start_value << ", length: " << length_value;
  }
}

TEST_F(StringDictionaryTest, RecoverZero) {
  const DictRef dict_ref(-1, 1);
  {
    StringDictionary string_dict(dict_ref, BASE_PATH1, false, false, g_cache_string_hash);
    size_t num_strings = string_dict.storageEntryCount();
    ASSERT_EQ(static_cast<size_t>(0), num_strings);
  }
  StringDictionary string_dict(dict_ref, BASE_PATH1, false, true, g_cache_string_hash);
  size_t num_strings = string_dict.storageEntryCount();
  ASSERT_EQ(static_cast<size_t>(0), num_strings);
}

TEST_F(StringDictionaryTest, RecoverAfterPersistentMappingGrowth) {
  const auto dictionary_path = std::string(BASE_PATH1) + "_mapping_growth";
  std::filesystem::remove_all(dictionary_path);
  std::filesystem::create_directories(dictionary_path);
  ScopeGuard remove_dictionary = [&dictionary_path] {
    std::filesystem::remove_all(dictionary_path);
  };

  constexpr size_t string_count{550000};
  constexpr size_t batch_size{16384};
  std::vector<std::string> strings;
  strings.reserve(string_count);
  for (size_t string_id = 0; string_id < string_count; ++string_id) {
    strings.emplace_back("mapping-growth-value-" + std::to_string(string_id));
  }

  ScopeGuard restore = [old = g_enable_stringdict_mremap_growth] {
    g_enable_stringdict_mremap_growth = old;
  };
#ifdef __linux__
  const auto growth_modes = {false, true};
#else
  const auto growth_modes = {false};
#endif
  for (bool use_mremap : growth_modes) {
    SCOPED_TRACE(use_mremap);
    g_enable_stringdict_mremap_growth = use_mremap;
    const auto initial_mmap_size = StringDictionary::getTotalMmapSize();
    const DictRef dict_ref(-1, 106);
    {
      StringDictionary dictionary(
          dict_ref, dictionary_path, false, false, g_cache_string_hash);
      const auto payload = std::filesystem::path(dictionary_path) / "DictPayload";
      const auto offsets = std::filesystem::path(dictionary_path) / "DictOffsets";
      const auto initial_payload = std::filesystem::file_size(payload);
      const auto initial_offsets = std::filesystem::file_size(offsets);
      std::vector<int32_t> string_ids(string_count);
      for (size_t batch_begin = 0; batch_begin < strings.size();
           batch_begin += batch_size) {
        const auto batch_end = std::min(batch_begin + batch_size, strings.size());
        std::vector<std::string> batch_strings(strings.begin() + batch_begin,
                                               strings.begin() + batch_end);
        dictionary.getOrAddBulk(batch_strings, string_ids.data() + batch_begin);
      }
      EXPECT_EQ(0, string_ids.front());
      EXPECT_EQ(static_cast<int32_t>(string_count - 1), string_ids.back());
      EXPECT_EQ(strings.back(), dictionary.getString(string_ids.back()));
      ASSERT_TRUE(dictionary.checkpoint());
      EXPECT_GT(std::filesystem::file_size(payload), initial_payload);
      EXPECT_GT(std::filesystem::file_size(offsets), initial_offsets);
      EXPECT_EQ(initial_mmap_size + std::filesystem::file_size(payload) +
                    std::filesystem::file_size(offsets),
                StringDictionary::getTotalMmapSize());
    }
    EXPECT_EQ(initial_mmap_size, StringDictionary::getTotalMmapSize());

    {
      StringDictionary recovered_dictionary(
          dict_ref, dictionary_path, false, true, g_cache_string_hash);
      EXPECT_EQ(string_count, recovered_dictionary.storageEntryCount());
      EXPECT_EQ(static_cast<int32_t>(string_count),
                recovered_dictionary.getOrAdd("tail"));
      EXPECT_EQ("tail", recovered_dictionary.getString(string_count));
      EXPECT_EQ(strings.front(), recovered_dictionary.getString(0));
      EXPECT_EQ(strings.back(),
                recovered_dictionary.getString(static_cast<int32_t>(string_count - 1)));
    }
    EXPECT_EQ(initial_mmap_size, StringDictionary::getTotalMmapSize());
  }
}

TEST_F(StringDictionaryTest, LazyHashRecoveryDefersLookupIndex) {
  ScopeGuard restore_flag = [original = g_enable_lazy_string_dictionary_hash_recovery] {
    g_enable_lazy_string_dictionary_hash_recovery = original;
  };
  const auto dictionary_path = std::string(BASE_PATH1) + "_lazy_hash_recovery";
  std::filesystem::remove_all(dictionary_path);
  std::filesystem::create_directories(dictionary_path);
  ScopeGuard remove_dictionary = [&dictionary_path] {
    std::filesystem::remove_all(dictionary_path);
  };

  constexpr size_t string_count{4096};
  std::vector<std::string> strings;
  strings.reserve(string_count);
  for (size_t string_id = 0; string_id < string_count; ++string_id) {
    strings.emplace_back("value-" + std::to_string(string_id));
  }

  const DictRef dict_ref(-1, 101);
  g_enable_lazy_string_dictionary_hash_recovery = false;
  {
    StringDictionary dictionary(
        dict_ref, dictionary_path, false, false, g_cache_string_hash);
    std::vector<int32_t> string_ids(string_count);
    dictionary.getOrAddBulk(strings, string_ids.data());
    ASSERT_TRUE(dictionary.checkpoint());
  }

  g_enable_lazy_string_dictionary_hash_recovery = true;
  StringDictionary recovered_dictionary(
      dict_ref, dictionary_path, false, true, g_cache_string_hash);
  EXPECT_EQ(string_count, recovered_dictionary.storageEntryCount());
  EXPECT_EQ("value-1024", recovered_dictionary.getString(1024));

  const auto deferred_cache_size = recovered_dictionary.computeCacheSize();
  const auto matching_ids = recovered_dictionary.getLike<int32_t>(
      "value-12%", false, false, '\\', string_count);
  EXPECT_FALSE(matching_ids.empty());
  EXPECT_LT(recovered_dictionary.computeCacheSize(), size_t(16 * 1024));

  EXPECT_EQ(1024, recovered_dictionary.getIdOfString(std::string_view("value-1024")));
  EXPECT_GT(recovered_dictionary.computeCacheSize(), deferred_cache_size);
  EXPECT_EQ(static_cast<int32_t>(string_count),
            recovered_dictionary.getOrAdd("new-value"));
  EXPECT_EQ(static_cast<int32_t>(string_count),
            recovered_dictionary.getIdOfString(std::string_view("new-value")));

  auto lazy_union_dictionary = std::make_shared<StringDictionary>(
      dict_ref, dictionary_path, false, true, g_cache_string_hash);
  const auto lazy_union_cache_size = lazy_union_dictionary->computeCacheSize();
  const DictRef union_source_ref(-1, 102);
  auto union_source_dictionary = std::make_shared<StringDictionary>(
      union_source_ref, "", true, false, g_cache_string_hash);
  union_source_dictionary->getOrAdd("value-1024");
  union_source_dictionary->getOrAdd("union-transient");

  StringDictionaryProxy lazy_union_proxy(
      lazy_union_dictionary, dict_ref, lazy_union_dictionary->storageEntryCount());
  StringDictionaryProxy union_source_proxy(union_source_dictionary,
                                           union_source_ref,
                                           union_source_dictionary->storageEntryCount());
  const auto union_id_map = lazy_union_proxy.transientUnion(union_source_proxy);
  EXPECT_EQ(1024, union_id_map[0]);
  EXPECT_LE(union_id_map[1], -2);
  EXPECT_GT(lazy_union_dictionary->computeCacheSize(), lazy_union_cache_size);
}

TEST_F(StringDictionaryTest, AppendAcrossEagerAndLazyReopens) {
  ScopeGuard restore = [old = g_enable_lazy_string_dictionary_hash_recovery] {
    g_enable_lazy_string_dictionary_hash_recovery = old;
  };
  const auto path = std::string(BASE_PATH1) + "_reopen_append";
  std::filesystem::remove_all(path);
  std::filesystem::create_directories(path);
  ScopeGuard cleanup = [&] { std::filesystem::remove_all(path); };
  const DictRef key(-1, 107);
  std::vector<std::string> expected;
  for (int id = 0; id < 4101; ++id) {
    expected.emplace_back(std::string(id % 43, 'p') + std::to_string(id));
  }
  {
    StringDictionary dict(key, path, false, false, g_cache_string_hash);
    std::vector<int32_t> ids(expected.size());
    dict.getOrAddBulk(expected, ids.data());
    ASSERT_TRUE(dict.checkpoint());
  }

  for (bool lazy : {false, true, false}) {
    SCOPED_TRACE(testing::Message() << "lazy=" << lazy << " count=" << expected.size());
    g_enable_lazy_string_dictionary_hash_recovery = lazy;
    StringDictionary dict(key, path, false, true, g_cache_string_hash);
    ASSERT_EQ(expected.size(), dict.storageEntryCount());
    const auto cache_before_lookup = dict.computeCacheSize();
    ASSERT_EQ(0, dict.getIdOfString(std::string_view(expected.front())));
    if (lazy) {
      EXPECT_GT(dict.computeCacheSize(), cache_before_lookup);
    } else {
      EXPECT_EQ(dict.computeCacheSize(), cache_before_lookup);
    }
    const auto next_id = static_cast<int32_t>(expected.size());
    expected.push_back("appended-" + std::to_string(next_id));
    ASSERT_EQ(next_id, dict.getOrAdd(expected.back()));
    ASSERT_EQ(next_id, dict.getOrAdd(expected.back()));
    ASSERT_EQ(expected.size(), dict.storageEntryCount());
    for (int32_t id = 0; id <= next_id; ++id) {
      ASSERT_EQ(expected[id], dict.getString(id)) << id;
      ASSERT_EQ(id, dict.getIdOfString(std::string_view(expected[id]))) << id;
    }
    ASSERT_TRUE(dict.checkpoint());
  }
}

TEST_F(StringDictionaryTest, ScanLookupCacheAccountsForHitsAndMissesUntilAppend) {
  ScopeGuard restore = [old = g_enable_lazy_string_dictionary_hash_recovery] {
    g_enable_lazy_string_dictionary_hash_recovery = old;
  };
  const auto path = std::string(BASE_PATH1) + "_scan_cache";
  std::filesystem::remove_all(path);
  std::filesystem::create_directories(path);
  ScopeGuard cleanup = [&] { std::filesystem::remove_all(path); };
  const DictRef key(-1, 109);
  const std::vector<std::string> words{"alpha", "beta"};
  for (bool lazy : {false, true}) {
    SCOPED_TRACE(lazy);
    g_enable_lazy_string_dictionary_hash_recovery = lazy;
    {
      StringDictionary writer(key, path, false, false, g_cache_string_hash);
      ASSERT_EQ(0, writer.getOrAdd(words.front()));
      ASSERT_TRUE(writer.checkpoint());
    }
    StringDictionary dict(key, path, false, true, g_cache_string_hash);
    std::vector<int32_t> ids(words.size());
    const auto baseline = dict.computeCacheSize();
    ASSERT_EQ(1u, dict.getBulk(words, ids.data(), 1));
    EXPECT_EQ((std::vector<int32_t>{0, StringDictionary::INVALID_STR_ID}), ids);
    const auto cached = dict.computeCacheSize();
    ASSERT_GE(cached, baseline);
    const auto scan_bytes = cached - baseline;
    EXPECT_EQ(lazy, scan_bytes > 0);
    ASSERT_EQ(1u, dict.getBulk(words, ids.data(), 1));
    EXPECT_EQ(cached, dict.computeCacheSize());

    // Finish building the hash before measuring what the append invalidates.
    ASSERT_EQ(0, dict.getIdOfString(std::string_view(words.front())));
    const auto before_append = dict.computeCacheSize();
    ASSERT_EQ(1, dict.getOrAdd(words.back()));
    EXPECT_EQ(before_append - scan_bytes, dict.computeCacheSize());
    ASSERT_EQ(0u, dict.getBulk(words, ids.data(), 2));
    EXPECT_EQ((std::vector<int32_t>{0, 1}), ids);
  }
}

TEST_F(StringDictionaryProxyTest, LazySelfStringOpUnionPreservesCanonicalPersistedIds) {
  ScopeGuard restore_translation = [old = g_enable_fast_string_op_translation] {
    g_enable_fast_string_op_translation = old;
  };
  g_enable_fast_string_op_translation = true;
  ScopeGuard restore_flag = [original = g_enable_lazy_string_dictionary_hash_recovery] {
    g_enable_lazy_string_dictionary_hash_recovery = original;
  };
  const auto dictionary_path = std::string(BASE_PATH1) + "_lazy_self_union";
  std::filesystem::remove_all(dictionary_path);
  std::filesystem::create_directories(dictionary_path);
  ScopeGuard remove_dictionary = [&dictionary_path] {
    std::filesystem::remove_all(dictionary_path);
  };

  const DictRef dict_ref(-1, 103);
  const std::vector<std::string> strings{"abc", "cba", "xyz", "foo"};
  g_enable_lazy_string_dictionary_hash_recovery = false;
  {
    StringDictionary dictionary(
        dict_ref, dictionary_path, false, false, g_cache_string_hash);
    std::vector<int32_t> string_ids(strings.size());
    dictionary.getOrAddBulk(strings, string_ids.data());
    ASSERT_TRUE(dictionary.checkpoint());
  }

  g_enable_lazy_string_dictionary_hash_recovery = true;
  auto dictionary = std::make_shared<StringDictionary>(
      dict_ref, dictionary_path, false, true, g_cache_string_hash);
  const auto deferred_cache_size = dictionary->computeCacheSize();
  StringDictionaryProxy proxy(dictionary, dict_ref, dictionary->storageEntryCount());
  const auto literal_ids = proxy.getOrAddTransientBulk({"abc", "zyx"});
  ASSERT_EQ(0, literal_ids[0]);
  ASSERT_LT(literal_ids[1], StringDictionary::INVALID_STR_ID);
  EXPECT_LT(dictionary->computeCacheSize() - deferred_cache_size, size_t{16 * 1024});
  const auto lookup_ids = proxy.getTransientBulk({"abc", "zyx", "missing"});
  ASSERT_EQ(0, lookup_ids[0]);
  ASSERT_EQ(literal_ids[1], lookup_ids[1]);
  ASSERT_EQ(StringDictionary::INVALID_STR_ID, lookup_ids[2]);
  const auto memoized_cache_size = dictionary->computeCacheSize();
  EXPECT_LT(memoized_cache_size - deferred_cache_size, size_t{16 * 1024});
  EXPECT_EQ(lookup_ids, proxy.getTransientBulk({"abc", "zyx", "missing"}));
  EXPECT_EQ(memoized_cache_size, dictionary->computeCacheSize());
  const StringOps_Namespace::StringOps reverse_op({StringOps_Namespace::StringOpInfo(
      SqlStringOpKind::REVERSE, SQLTypeInfo(kTEXT), {})});

  const auto id_map = proxy.buildUnionTranslationMapToOtherProxy(&proxy, reverse_op);
  ASSERT_EQ(1, id_map[0]);
  ASSERT_EQ(0, id_map[1]);
  ASSERT_EQ(literal_ids[1], id_map[2]);
  EXPECT_EQ("zyx", proxy.getString(id_map[2]));
  ASSERT_LT(id_map[3], StringDictionary::INVALID_STR_ID);
  EXPECT_EQ("oof", proxy.getString(id_map[3]));
  EXPECT_EQ(2, id_map[literal_ids[1]]);
  EXPECT_EQ(size_t{1}, id_map.numUntranslatedStrings());
  EXPECT_LT(dictionary->computeCacheSize() - deferred_cache_size, size_t{16 * 1024});
}

TEST_F(StringDictionaryProxyTest, JsonValueKeepsEmptyAndNullIdsDistinct) {
  ScopeGuard restore = [fast = g_enable_fast_string_op_translation,
                        lazy = g_enable_lazy_string_dictionary_hash_recovery] {
    g_enable_fast_string_op_translation = fast;
    g_enable_lazy_string_dictionary_hash_recovery = lazy;
  };
  const DictRef key(-1, 112);
  const auto path = std::string(BASE_PATH1) + "_json_value";
  std::filesystem::create_directories(path);
  ScopeGuard cleanup = [&] { std::filesystem::remove_all(path); };
  {
    StringDictionary writer(key, path, false, false, g_cache_string_hash);
    ASSERT_EQ(0, writer.getOrAdd(R"({"k":""})"));
    ASSERT_EQ(1, writer.getOrAdd("{}"));
    ASSERT_TRUE(writer.checkpoint());
  }
  std::string json_path = "$.k";
  Datum literal;
  literal.stringval = &json_path;
  const StringOps_Namespace::StringOps ops({StringOps_Namespace::StringOpInfo(
      SqlStringOpKind::JSON_VALUE, SQLTypeInfo(kTEXT), {{1, {kTEXT, literal}}})});
  std::string absent_path = "$.absent";
  literal.stringval = &absent_path;
  const StringOps_Namespace::StringOps absent({StringOps_Namespace::StringOpInfo(
      SqlStringOpKind::JSON_VALUE, SQLTypeInfo(kTEXT), {{1, {kTEXT, literal}}})});
  for (auto [fast, lazy] : {std::pair{false, false},
                            std::pair{false, true},
                            std::pair{true, false},
                            std::pair{true, true}}) {
    SCOPED_TRACE(::testing::Message() << "fast=" << fast << ", lazy=" << lazy);
    g_enable_fast_string_op_translation = fast;
    g_enable_lazy_string_dictionary_hash_recovery = lazy;
    auto dictionary =
        std::make_shared<StringDictionary>(key, path, false, true, g_cache_string_hash);
    StringDictionaryProxy proxy(dictionary, key, 2);
    const auto inputs = proxy.getOrAddTransientBulk({R"({"k": ""})", R"({"k":null})"});
    const auto null_id = inline_int_null_value<int32_t>();
    const auto missing = proxy.buildUnionTranslationMapToOtherProxy(&proxy, absent);
    EXPECT_EQ(null_id, missing[0]);
    EXPECT_EQ(null_id, missing[inputs[0]]);
    EXPECT_EQ(2u, proxy.transientEntryCount());
    const auto map = proxy.buildUnionTranslationMapToOtherProxy(&proxy, ops);
    ASSERT_NE(null_id, map[0]);
    ASSERT_NE(StringDictionary::INVALID_STR_ID, map[0]);
    EXPECT_EQ("", proxy.getString(map[0]));
    EXPECT_EQ(map[0], map[inputs[0]]);
    EXPECT_EQ(null_id, map[1]);
    EXPECT_EQ(null_id, map[inputs[1]]);
    EXPECT_EQ(3u, proxy.transientEntryCount());
    EXPECT_EQ(2u, map.numUntranslatedStrings());
    EXPECT_EQ(2u, dictionary->storageEntryCount());

    const DictRef peer_key(-1, 113);
    auto peer_dict = std::make_shared<StringDictionary>(
        peer_key, "", true, false, g_cache_string_hash);
    ASSERT_EQ(0, peer_dict->getOrAdd("other"));
    StringDictionaryProxy peer(peer_dict, peer_key, peer_dict->storageEntryCount());
    const auto before = proxy.buildIntersectionTranslationMapToOtherProxy(&peer, {});
    EXPECT_EQ(StringDictionary::INVALID_STR_ID, before[map[0]]);
    EXPECT_EQ(0u, peer.transientEntryCount());
    const auto peer_empty = peer.getOrAddTransientEmpty();
    ASSERT_NE(map[0], peer_empty);
    const auto after = proxy.buildIntersectionTranslationMapToOtherProxy(&peer, {});
    EXPECT_EQ(peer_empty, after[map[0]]);
    EXPECT_EQ(before.numUntranslatedStrings(), 1 + after.numUntranslatedStrings());
    EXPECT_EQ(1u, peer.transientEntryCount());
  }
}

TEST_F(StringDictionaryProxyTest, LazySelfSubstringUnionHandlesAbsentSourceLengths) {
  ScopeGuard restore_translation = [old = g_enable_fast_string_op_translation] {
    StringDictionary::clearSelfTranslationCache();
    g_enable_fast_string_op_translation = old;
  };
  g_enable_fast_string_op_translation = true;
  ScopeGuard restore_flag = [original = g_enable_lazy_string_dictionary_hash_recovery] {
    g_enable_lazy_string_dictionary_hash_recovery = original;
  };
  const auto dictionary_path = std::string(BASE_PATH1) + "_lazy_self_substring_union";
  std::filesystem::remove_all(dictionary_path);
  std::filesystem::create_directories(dictionary_path);
  ScopeGuard remove_dictionary = [&dictionary_path] {
    std::filesystem::remove_all(dictionary_path);
  };

  const DictRef dict_ref(-1, 105);
  const std::vector<std::string> strings{"13-555", "31-555", "13-777"};
  g_enable_lazy_string_dictionary_hash_recovery = false;
  {
    StringDictionary dictionary(
        dict_ref, dictionary_path, false, false, g_cache_string_hash);
    std::vector<int32_t> string_ids(strings.size());
    dictionary.getOrAddBulk(strings, string_ids.data());
    ASSERT_TRUE(dictionary.checkpoint());
  }

  Datum start;
  start.bigintval = 1;
  Datum length;
  length.bigintval = 2;
  const StringOps_Namespace::StringOps substring_op({StringOps_Namespace::StringOpInfo(
      SqlStringOpKind::SUBSTRING,
      SQLTypeInfo(kTEXT),
      {{1, {kBIGINT, start}}, {2, {kBIGINT, length}}})});

  g_enable_lazy_string_dictionary_hash_recovery = true;
  auto dictionary = std::make_shared<StringDictionary>(
      dict_ref, dictionary_path, false, true, g_cache_string_hash);
  const auto deferred_cache_size = dictionary->computeCacheSize();
  StringDictionaryProxy proxy(dictionary, dict_ref, dictionary->storageEntryCount());
  const auto id_map = proxy.buildUnionTranslationMapToOtherProxy(&proxy, substring_op);

  ASSERT_LT(id_map[0], StringDictionary::INVALID_STR_ID);
  ASSERT_LT(id_map[1], StringDictionary::INVALID_STR_ID);
  EXPECT_EQ(id_map[0], id_map[2]);
  EXPECT_NE(id_map[0], id_map[1]);
  EXPECT_EQ("13", proxy.getString(id_map[0]));
  EXPECT_EQ("31", proxy.getString(id_map[1]));
  EXPECT_EQ(strings.size(), id_map.numUntranslatedStrings());
  EXPECT_LT(dictionary->computeCacheSize() - deferred_cache_size, size_t{16 * 1024});

  StringDictionaryProxy first(dictionary, dict_ref, strings.size());
  const auto stored = first.getOrBuildSelfTranslation(substring_op);
  const auto expanded = first.getOrBuildSelfTranslation(substring_op);
  StringDictionaryProxy second(dictionary, dict_ref, strings.size());
  EXPECT_EQ(stored, second.getOrBuildSelfTranslation(substring_op));
  EXPECT_EQ(expanded, second.getOrBuildSelfTranslation(substring_op));
  EXPECT_EQ("13", second.getString((*expanded)[0]));
  EXPECT_EQ("31", second.getString((*expanded)[1]));
  EXPECT_EQ((*expanded)[0], (*expanded)[(*stored)[0]]);
  EXPECT_LT(dictionary->computeCacheSize() - deferred_cache_size, size_t{16 * 1024});
}

TEST_F(StringDictionaryProxyTest, PackedTranslationsRequireExactMapAndGeneration) {
  ScopeGuard restore = [fast = g_enable_fast_string_op_translation,
                        bytes = g_self_translation_cache_bytes] {
    g_enable_fast_string_op_translation = fast;
    g_self_translation_cache_bytes = bytes;
    StringDictionary::clearSelfTranslationCache();
  };
  g_enable_fast_string_op_translation = true;
  g_self_translation_cache_bytes = 1 << 20;
  const DictRef key(1, 101);
  const StringOps_Namespace::StringOps reverse({StringOps_Namespace::StringOpInfo(
      SqlStringOpKind::REVERSE, SQLTypeInfo(kTEXT), {})});
  auto dict = std::make_shared<StringDictionary>(key, "", true, false);
  dict->getOrAdd("abc");
  dict->getOrAdd("xx");
  StringDictionaryProxy local(dict, key, 2);
  auto stored = local.getOrBuildSelfTranslation(reverse);
  auto packed = local.packedSelfTranslation(stored.get());
  ASSERT_TRUE(packed);
  const auto zero = -stored->domainStart();
  EXPECT_EQ((*stored)[0], packed[zero]);
  EXPECT_EQ(1, packed[zero + 1]);
  auto expanded = local.getOrBuildSelfTranslation(reverse);
  auto extra = local.packedSelfTranslation(expanded.get());
  ASSERT_TRUE(extra);
  EXPECT_EQ(packed, local.packedSelfTranslation(stored.get()));
  for (size_t i = 0; i < expanded->size(); ++i) {
    EXPECT_EQ(expanded->data()[i], extra[i] == INT8_MIN ? INT32_MIN : int32_t(extra[i]));
  }
  dict->getOrAdd("new");
  EXPECT_FALSE(local.packedSelfTranslation(stored.get()));
  EXPECT_EQ((*stored)[0], packed[zero]);
  // A stored ID of 128 does not fit, even with no transient values.
  auto large = std::make_shared<StringDictionary>(key, "", true, false);
  for (int i = 0; i <= 128; ++i) {
    large->getOrAdd(std::string(i + 1, 'x'));
  }
  StringDictionaryProxy other(large, key, 129);
  auto wide = other.getOrBuildSelfTranslation(reverse);
  ASSERT_EQ(128, (*wide)[128]);
  EXPECT_FALSE(other.packedSelfTranslation(wide.get()));
  EXPECT_FALSE(other.packedSelfTranslation(stored.get()));
}

TEST_F(StringDictionaryProxyTest, PackedTranslationDistinguishesNullFromTransient) {
  ScopeGuard restore = [fast = g_enable_fast_string_op_translation,
                        bytes = g_self_translation_cache_bytes] {
    g_enable_fast_string_op_translation = fast;
    g_self_translation_cache_bytes = bytes;
    StringDictionary::clearSelfTranslationCache();
  };
  g_enable_fast_string_op_translation = true;
  g_self_translation_cache_bytes = 1 << 20;
  const DictRef key(1, 102);
  auto dict = std::make_shared<StringDictionary>(key, "", true, false);
  dict->getOrAdd("abcXY");
  dict->getOrAdd("abc");
  dict->getOrAdd("abcZZ");
  dict->getOrAdd("XY");
  StringDictionaryProxy proxy(dict, key, 4);
  Datum start;
  start.bigintval = 4;
  Datum length;
  length.bigintval = 2;
  const StringOps_Namespace::StringOps substring({StringOps_Namespace::StringOpInfo(
      SqlStringOpKind::SUBSTRING,
      SQLTypeInfo(kTEXT),
      {{1, {kBIGINT, start}}, {2, {kBIGINT, length}}})});
  const auto map = proxy.getOrBuildSelfTranslation(substring);
  const auto packed = proxy.packedSelfTranslation(map.get());
  ASSERT_TRUE(packed);
  const auto zero = -map->domainStart();
  EXPECT_EQ(3, packed[zero]);
  ASSERT_EQ(INT32_MIN, (*map)[1]);
  EXPECT_EQ(INT8_MIN, packed[zero + 1]);
  ASSERT_LT((*map)[2], StringDictionary::INVALID_STR_ID);
  EXPECT_NE(INT8_MIN, packed[zero + 2]);
  EXPECT_EQ((*map)[2], packed[zero + 2]);
}

TEST_F(StringDictionaryProxyTest, SelfTranslationsPublishAndRetireOneDictionary) {
  ScopeGuard restore = [fast = g_enable_fast_string_op_translation,
                        bytes = g_self_translation_cache_bytes] {
    g_enable_fast_string_op_translation = fast;
    g_self_translation_cache_bytes = bytes;
    StringDictionary::clearSelfTranslationCache();
  };
  g_enable_fast_string_op_translation = true;
  const DictRef key(1, 101);
  const auto make_dictionary = [&](const std::string& value) {
    auto dict = std::make_shared<StringDictionary>(key, "", true, false);
    dict->getOrAdd(value);
    return dict;
  };
  const StringOps_Namespace::StringOps reverse({StringOps_Namespace::StringOpInfo(
      SqlStringOpKind::REVERSE, SQLTypeInfo(kTEXT), {})});
  auto dict = make_dictionary("abc");
  const auto before = dict->computeCacheSize();
  for (size_t bytes : {0, 1}) {
    g_self_translation_cache_bytes = bytes;
    StringDictionaryProxy local(dict, key, 1);
    const auto map = local.getOrBuildSelfTranslation(reverse);
    EXPECT_EQ("cba", local.getString((*map)[0]));
    EXPECT_EQ(before, dict->computeCacheSize());
  }
  g_self_translation_cache_bytes = 1 << 20;
  std::promise<void> ready;
  auto start = ready.get_future().share();
  std::vector<std::future<std::string>> results;
  for (int i = 0; i < 4; ++i) {
    results.emplace_back(std::async(std::launch::async, [&, start] {
      StringDictionaryProxy local(dict, key, 1);
      start.wait();
      const auto map = local.getOrBuildSelfTranslation(reverse);
      return local.getString((*map)[0]);
    }));
  }
  ready.set_value();
  for (auto& result : results) {
    EXPECT_EQ("cba", result.get());
  }
  EXPECT_GT(dict->computeCacheSize(), before);
  StringDictionaryProxy retained(dict, key, 1);
  const auto old = retained.getOrBuildSelfTranslation(reverse);
  // Reuse of the same key and generation does not imply the same dictionary.
  auto other = make_dictionary("def");
  const auto other_before = other->computeCacheSize();
  StringDictionaryProxy replacement(other, key, 1);
  const auto current = replacement.getOrBuildSelfTranslation(reverse);
  EXPECT_NE(old, current);
  EXPECT_EQ("fed", replacement.getString((*current)[0]));
  EXPECT_EQ(before, dict->computeCacheSize());
  EXPECT_GT(other->computeCacheSize(), other_before);
  StringDictionary::clearSelfTranslationCache();
  EXPECT_EQ(other_before, other->computeCacheSize());
  EXPECT_EQ("cba", retained.getString((*old)[0]));
  EXPECT_EQ("fed", replacement.getString((*current)[0]));

  // A prior snapshot must not displace a map for a longer stored domain.
  other->getOrAdd("ghi");
  StringDictionaryProxy grown(other, key, 2);
  const auto after = grown.getOrBuildSelfTranslation(reverse);
  EXPECT_EQ(2, after->domainEnd());
  EXPECT_EQ("ihg", grown.getString((*after)[1]));
  StringDictionaryProxy earlier(other, key, 1);
  const auto shorter = earlier.getOrBuildSelfTranslation(reverse);
  EXPECT_EQ(1, shorter->domainEnd());
  EXPECT_EQ("fed", earlier.getString((*shorter)[0]));
  StringDictionaryProxy replay(other, key, 2);
  EXPECT_EQ(after, replay.getOrBuildSelfTranslation(reverse));
  const auto expanded = grown.getOrBuildSelfTranslation(reverse);
  EXPECT_NE(after, expanded);
  EXPECT_EQ(2u, expanded->numTransients());
  EXPECT_EQ(expanded, replay.getOrBuildSelfTranslation(reverse));
  EXPECT_EQ("ghi", replay.getString((*expanded)[(*after)[1]]));
  other->getOrAdd("fed");
  auto uncached = make_dictionary("def");
  uncached->getOrAdd("ghi");
  uncached->getOrAdd("fed");
  EXPECT_EQ(uncached->computeCacheSize(), other->computeCacheSize());
}

TEST_F(StringDictionaryProxyTest, LazySelfStringOpUnionCoalescesParallelCandidates) {
  ScopeGuard restore_translation = [old = g_enable_fast_string_op_translation] {
    g_enable_fast_string_op_translation = old;
  };
  g_enable_fast_string_op_translation = true;
  ScopeGuard restore_flag = [original = g_enable_lazy_string_dictionary_hash_recovery] {
    g_enable_lazy_string_dictionary_hash_recovery = original;
  };
  const auto dictionary_path = std::string(BASE_PATH1) + "_lazy_self_union_parallel";
  std::filesystem::remove_all(dictionary_path);
  std::filesystem::create_directories(dictionary_path);
  ScopeGuard remove_dictionary = [&dictionary_path] {
    std::filesystem::remove_all(dictionary_path);
  };

  constexpr size_t case_variant_count{4096};
  const std::string persisted_canonical{"abcdefghijkl"};
  const std::string transient_canonical{"mnopqrstuvwx"};
  const auto case_variant = [](const std::string& canonical, const size_t mask) {
    auto variant = canonical;
    for (size_t char_idx = 0; char_idx < variant.size(); ++char_idx) {
      if (mask & (size_t{1} << char_idx)) {
        variant[char_idx] -= 'a' - 'A';
      }
    }
    return variant;
  };

  std::vector<std::string> strings;
  strings.reserve(case_variant_count * 2 - 1);
  for (size_t mask = 0; mask < case_variant_count; ++mask) {
    strings.emplace_back(case_variant(persisted_canonical, mask));
  }
  for (size_t mask = 1; mask < case_variant_count; ++mask) {
    strings.emplace_back(case_variant(transient_canonical, mask));
  }

  const DictRef dict_ref(-1, 104);
  g_enable_lazy_string_dictionary_hash_recovery = false;
  {
    StringDictionary dictionary(
        dict_ref, dictionary_path, false, false, g_cache_string_hash);
    std::vector<int32_t> string_ids(strings.size());
    dictionary.getOrAddBulk(strings, string_ids.data());
    ASSERT_TRUE(dictionary.checkpoint());
  }

  g_enable_lazy_string_dictionary_hash_recovery = true;
  auto dictionary = std::make_shared<StringDictionary>(
      dict_ref, dictionary_path, false, true, g_cache_string_hash);
  StringDictionaryProxy proxy(dictionary, dict_ref, dictionary->storageEntryCount());
  const StringOps_Namespace::StringOps lower_op({StringOps_Namespace::StringOpInfo(
      SqlStringOpKind::LOWER, SQLTypeInfo(kTEXT), {})});

  const auto id_map = proxy.buildUnionTranslationMapToOtherProxy(&proxy, lower_op);
  for (size_t string_id = 0; string_id < case_variant_count; ++string_id) {
    EXPECT_EQ(0, id_map[string_id]);
  }
  const auto transient_id = id_map[case_variant_count];
  ASSERT_LT(transient_id, StringDictionary::INVALID_STR_ID);
  EXPECT_EQ(transient_canonical, proxy.getString(transient_id));
  for (size_t string_id = case_variant_count; string_id < strings.size(); ++string_id) {
    EXPECT_EQ(transient_id, id_map[string_id]);
  }
  EXPECT_EQ(case_variant_count - 1, id_map.numUntranslatedStrings());
}

TEST_F(StringDictionaryTest, ManyAddsAndGets) {
  const DictRef dict_ref(-1, 1);
  StringDictionary string_dict(dict_ref, BASE_PATH1, false, false, g_cache_string_hash);
  for (int i = 0; i < g_op_count; ++i) {
    CHECK_EQ(i, string_dict.getOrAdd(std::to_string(i)));
  }
  for (int i = 0; i < g_op_count; ++i) {
    CHECK_EQ(i, string_dict.getOrAdd(std::to_string(i)));
  }
  for (int i = 0; i < g_op_count; ++i) {
    CHECK_EQ(std::to_string(i), string_dict.getString(i));
  }
}

TEST_F(StringDictionaryTest, RecoverMany) {
  const DictRef dict_ref(-1, 1);
  StringDictionary string_dict(dict_ref, BASE_PATH1, false, true, g_cache_string_hash);
  size_t num_strings = string_dict.storageEntryCount();
  ASSERT_EQ(static_cast<size_t>(g_op_count), num_strings);
  for (int i = 0; i < g_op_count; ++i) {
    CHECK_EQ(i, string_dict.getOrAdd(std::to_string(i)));
  }
  for (int i = 0; i < g_op_count; ++i) {
    CHECK_EQ(std::to_string(i), string_dict.getString(i));
  }
}

TEST_F(StringDictionaryTest, GetStringViews) {
  const DictRef dict_ref(-1, 1);
  std::shared_ptr<StringDictionary> string_dict = std::make_shared<StringDictionary>(
      dict_ref, BASE_PATH1, false, false, g_cache_string_hash);
  std::vector<std::string> strings;
  std::vector<int32_t> string_ids(g_op_count);
  for (int i = 0; i < g_op_count; ++i) {
    strings.emplace_back(std::to_string(i));
  }
  string_dict->getOrAddBulk(strings, string_ids.data());

  const auto string_views = string_dict->getStringViews();
  ASSERT_EQ(string_views.size(), static_cast<size_t>(g_op_count));
  for (int i = 0; i < g_op_count; ++i) {
    ASSERT_EQ(strings[i], std::string(string_views[i]));
  }
}

TEST_F(StringDictionaryTest, GetOrAddBulk) {
  const DictRef dict_ref(-1, 1);
  StringDictionary string_dict(dict_ref, BASE_PATH1, false, false, g_cache_string_hash);
  {
    // First insert all new strings
    std::vector<int32_t> string_ids(g_op_count);
    std::vector<std::string> strings;
    strings.reserve(g_op_count);
    for (int i = 0; i < g_op_count; ++i) {
      if (i % 2 == 0) {
        strings.emplace_back(std::to_string(i));
      } else {
        strings.emplace_back(std::to_string(i * -1));
      }
    }
    string_dict.getOrAddBulk(strings, string_ids.data());
    for (int i = 0; i < g_op_count; ++i) {
      if (i % 2 == 0) {
        ASSERT_EQ(std::to_string(string_ids[i]), strings[i]);
      } else {
        ASSERT_EQ(std::to_string(string_ids[i] * -1), strings[i]);
      }
    }
  }

  {
    // Now insert half new, half existing strings
    // Even idxs are existing, odd are new
    std::vector<int32_t> string_ids(g_op_count);
    std::vector<std::string> strings;
    strings.reserve(g_op_count);
    for (int i = 0; i < g_op_count; ++i) {
      if (i % 2 == 0) {
        strings.emplace_back(std::to_string(i));
      } else {
        strings.emplace_back(std::to_string(g_op_count + i / 2));
      }
    }
    string_dict.getOrAddBulk(strings, string_ids.data());
    for (int i = 0; i < g_op_count; ++i) {
      // Even though the if and else branches result in the same test, both are
      // left help diagnose the source of test failures
      // (existing strings for the if branch and new strings for the else branch)
      if (i % 2 == 0) {
        // Existing strings
        ASSERT_EQ(std::to_string(string_ids[i]), strings[i]);
      } else {
        // New strings
        ASSERT_EQ(std::to_string(string_ids[i]), strings[i]);
      }
    }
  }
}

TEST_F(StringDictionaryTest, ParallelGetOrAddBulkDeduplicatesInitialString) {
  ScopeGuard restore_parallel_mode = [original = g_enable_stringdict_parallel] {
    g_enable_stringdict_parallel = original;
  };
  g_enable_stringdict_parallel = true;

  const DictRef dict_ref(-1, 106);
  StringDictionary string_dict(dict_ref, "", true, false, g_cache_string_hash);
  const std::vector<std::string> strings{"A", "A", "B", "A", "B"};
  std::vector<int32_t> string_ids(strings.size());

  string_dict.getOrAddBulk(strings, string_ids.data());

  EXPECT_EQ((std::vector<int32_t>{0, 0, 1, 0, 1}), string_ids);
  EXPECT_EQ(size_t{2}, string_dict.storageEntryCount());
  EXPECT_EQ("A", string_dict.getString(0));
  EXPECT_EQ("B", string_dict.getString(1));
}

TEST_F(StringDictionaryTest, GetBulk) {
  const DictRef dict_ref(-1, 1);
  // Use existing dictionary from GetOrAddBulk
  StringDictionary string_dict(dict_ref, BASE_PATH1, false, true, g_cache_string_hash);
  {
    // First iteration is identical to first of GetOrAddBulk, and results should be the
    // same
    std::vector<int32_t> string_ids(g_op_count);
    std::vector<std::string> strings;
    strings.reserve(g_op_count);
    for (int i = 0; i < g_op_count; ++i) {
      if (i % 2 == 0) {
        strings.emplace_back(std::to_string(i));
      } else {
        strings.emplace_back(std::to_string(i * -1));
      }
    }
    string_dict.getBulk(strings, string_ids.data());
    for (int i = 0; i < g_op_count; ++i) {
      if (i % 2 == 0) {
        ASSERT_EQ(std::to_string(string_ids[i]), strings[i]);
      } else {
        ASSERT_EQ(std::to_string(string_ids[i] * -1), strings[i]);
      }
    }
  }
  {
    // Second iteration - even idxs exist, odd do not and should return INVALID_STR_ID
    std::vector<int32_t> string_ids(g_op_count);
    std::vector<std::string> strings;
    strings.reserve(g_op_count);
    for (int i = 0; i < g_op_count; ++i) {
      if (i % 2 == 0) {
        strings.emplace_back(std::to_string(i));
      } else {
        // Won't exist in dictionary
        strings.emplace_back(std::to_string(g_op_count * 2 + i));
      }
    }
    string_dict.getBulk(strings, string_ids.data());
    const std::string invalid_str_id_as_string =
        std::to_string(StringDictionary::INVALID_STR_ID);
    for (int i = 0; i < g_op_count; ++i) {
      if (i % 2 == 0) {
        ASSERT_EQ(std::to_string(string_ids[i]), strings[i]);
      } else {
        ASSERT_EQ(string_ids[i], StringDictionary::INVALID_STR_ID);
      }
    }
  }
}

TEST_F(StringDictionaryTest, BuildTranslationMap) {
  const DictRef dict_ref1(-1, 1);
  const DictRef dict_ref2(-1, 2);
  std::shared_ptr<StringDictionary> source_string_dict =
      std::make_shared<StringDictionary>(
          dict_ref1, BASE_PATH1, false, false, g_cache_string_hash);
  std::shared_ptr<StringDictionary> dest_string_dict = std::make_shared<StringDictionary>(
      dict_ref2, BASE_PATH2, false, false, g_cache_string_hash);

  // Prep: insert g_op_count strings into source_string_dict
  std::vector<int32_t> string_ids(g_op_count);
  std::vector<std::string> strings;
  strings.reserve(g_op_count);
  for (int i = 0; i < g_op_count; ++i) {
    strings.emplace_back(std::to_string(i));
  }
  source_string_dict->getOrAddBulk(strings, string_ids.data());
  auto dummy_callback = [](const std::string_view& source_string,
                           const int32_t source_string_id) { return false; };
  {
    // First try to translate to empty dictionary.
    // Should get back all INVALID_STR_IDs

    const auto translated_ids = source_string_dict->buildDictionaryTranslationMap(
        dest_string_dict, dummy_callback);
    const size_t num_ids = translated_ids.size();
    ASSERT_EQ(num_ids, source_string_dict->storageEntryCount());
    for (size_t idx = 0; idx < num_ids; ++idx) {
      ASSERT_EQ(translated_ids[idx], StringDictionary::INVALID_STR_ID);
    }
  }

  {
    // Now insert the same strings inserted into source_string_dict,
    // but in reversed order and missing the first 2 strings in the source
    // dictionary. Make sure they translate correctly, and that the missing
    // strings translate to INVALID_STR_ID
    std::vector<std::string> reversed_strings;
    constexpr int32_t num_missing_strings{2};
    ASSERT_LE(num_missing_strings, g_op_count);
    std::vector<int32_t> reversed_string_ids(g_op_count - num_missing_strings);
    for (int i = 0; i < g_op_count - num_missing_strings; ++i) {
      reversed_strings.emplace_back(std::to_string(g_op_count - i - 1));
    }
    dest_string_dict->getOrAddBulk(reversed_strings, reversed_string_ids.data());
    ASSERT_EQ(dest_string_dict->storageEntryCount(), reversed_strings.size());
    const auto translated_ids = source_string_dict->buildDictionaryTranslationMap(
        dest_string_dict, dummy_callback);
    const size_t num_ids = translated_ids.size();
    ASSERT_EQ(num_ids, static_cast<size_t>(g_op_count));
    ASSERT_EQ(num_ids,
              reversed_strings.size() + static_cast<size_t>(num_missing_strings));
    for (int32_t idx = 0; idx < static_cast<int32_t>(num_ids); ++idx) {
      if (idx < num_missing_strings) {
        ASSERT_EQ(translated_ids[idx], StringDictionary::INVALID_STR_ID);
      } else {
        ASSERT_EQ(translated_ids[idx], g_op_count - idx - 1);
      }
    }
  }
}

static shared::StringDictKey test_source_dict_key{1, 1};
static shared::StringDictKey test_dest_dict_key{1, 2};

TEST_F(StringDictionaryProxyTest, GetStringsDecodesPersistedTransientAndNullIds) {
  const DictRef ref(-1, 4);
  auto dict =
      std::make_shared<StringDictionary>(ref, "", true, false, g_cache_string_hash);
  std::vector<std::string> stored;
  for (size_t i = 0; i < 3000; ++i) {
    stored.push_back("persisted-" + std::to_string(i));
  }
  std::vector<int32_t> ids(stored.size());
  dict->getOrAddBulk(stored, ids.data());
  StringDictionaryProxy proxy(dict, ref, dict->storageEntryCount());
  const auto first = proxy.getOrAddTransient(std::string("first"));
  const auto second = proxy.getOrAddTransient(std::string("second"));
  ASSERT_LT(first, StringDictionary::INVALID_STR_ID);
  ASSERT_LT(second, StringDictionary::INVALID_STR_ID);
  ASSERT_NE(first, second);

  ScopeGuard restore = [old = g_enable_stringdict_parallel] {
    g_enable_stringdict_parallel = old;
  };
  for (bool parallel : {false, true}) {
    g_enable_stringdict_parallel = parallel;
    for (size_t n : {0, 17, 9999, 10000, 25000}) {
      SCOPED_TRACE(::testing::Message() << "parallel=" << parallel << ", size=" << n);
      std::vector<int32_t> request;
      std::vector<std::string> expected;
      for (size_t i = 0; i < n; ++i) {
        const auto idx = i * 7 % stored.size();
        switch (i % 5) {
          case 0:
            request.push_back(inline_int_null_value<int32_t>());
            expected.emplace_back();
            break;
          case 1:
            request.push_back(first);
            expected.emplace_back("first");
            break;
          case 2:
            request.push_back(second);
            expected.emplace_back("second");
            break;
          default:
            request.push_back(ids[idx]);
            expected.push_back(stored[idx]);
        }
      }
      ASSERT_EQ(expected, proxy.getStrings(request));
    }
  }
}

TEST_F(StringDictionaryProxyTest, DecodeWhilePublishingTransient) {
  const DictRef ref(-1, 8);
  auto dict =
      std::make_shared<StringDictionary>(ref, "", true, false, g_cache_string_hash);
  const auto stored = dict->getOrAdd("stored");
  StringDictionaryProxy proxy(dict, ref, dict->storageEntryCount());
  const auto first = proxy.getOrAddTransient(std::string("first"));

  std::promise<void> start;
  auto reader = std::async(std::launch::async, [&, ready = start.get_future()] {
    ready.wait();
    return proxy.getStrings({first, stored, first});
  });
  start.set_value();
  const auto second = proxy.getOrAddTransient(std::string("second"));
  EXPECT_EQ((std::vector<std::string>{"first", "stored", "first"}), reader.get());
  EXPECT_EQ((std::vector<std::string>{"first", "second"}),
            proxy.getStrings({first, second}));
}

TEST_F(StringDictionaryProxyTest, StorageEntryCountIsBoundedByGenerationAndDictionary) {
  const DictRef ref(-1, 5);
  auto dict =
      std::make_shared<StringDictionary>(ref, "", true, false, g_cache_string_hash);
  dict->getOrAdd("a");
  const auto b = dict->getOrAdd("b");
  const auto c = dict->getOrAdd("c");
  StringDictionaryProxy bounded(dict, ref, 2);
  StringDictionaryProxy oversized(dict, ref, 100);
  StringDictionaryProxy live(dict, ref, -1);
  EXPECT_EQ(size_t(2), bounded.storageEntryCount());
  EXPECT_EQ(size_t(3), oversized.storageEntryCount());
  EXPECT_EQ(size_t(3), live.storageEntryCount());
  dict->getOrAdd("d");
  EXPECT_EQ(size_t(2), bounded.storageEntryCount());
  EXPECT_EQ(size_t(4), oversized.storageEntryCount());
  EXPECT_EQ(size_t(4), live.storageEntryCount());
  EXPECT_EQ(StringDictionary::INVALID_STR_ID, bounded.getIdOfString("c"));
  EXPECT_EQ("b", bounded.getString(b));
  EXPECT_THROW(bounded.getString(c), std::out_of_range);
  EXPECT_EQ("c", oversized.getString(c));
}

TEST_F(StringDictionaryProxyTest, GetOrAddTransient) {
  const DictRef dict_ref(-1, 1);
  std::shared_ptr<StringDictionary> string_dict = std::make_shared<StringDictionary>(
      dict_ref, BASE_PATH1, false, false, g_cache_string_hash);

  // Prep underlying dictionary data
  std::vector<int32_t> string_ids(g_op_count);
  std::vector<std::string> strings;
  strings.reserve(g_op_count);
  for (int i = 0; i < g_op_count; ++i) {
    if (i % 2 == 0) {
      strings.emplace_back(std::to_string(i));
    } else {
      strings.emplace_back(std::to_string(i * -1));
    }
  }
  string_dict->getOrAddBulk(strings, string_ids.data());

  // Now make proxy from dictionary

  StringDictionaryProxy string_dict_proxy(
      string_dict, test_source_dict_key, string_dict->storageEntryCount());

  {
    // First iteration is identical to first of the StringDictionary GetOrAddBulk test,
    // and results should be the same
    std::vector<std::string> strings;
    std::vector<int32_t> string_ids(g_op_count);
    strings.reserve(g_op_count);
    for (int i = 0; i < g_op_count; ++i) {
      if (i % 2 == 0) {
        strings.emplace_back(std::to_string(i));
      } else {
        strings.emplace_back(std::to_string(i * -1));
      }
    }

    for (int i = 0; i < g_op_count; ++i) {
      string_ids[i] = string_dict_proxy.getOrAddTransient(strings[i]);
    }

    for (int i = 0; i < g_op_count; ++i) {
      if (i % 2 == 0) {
        ASSERT_EQ(std::to_string(string_ids[i]), strings[i]);
      } else {
        ASSERT_EQ(std::to_string(string_ids[i] * -1), strings[i]);
      }
    }
  }

  {
    // Now make the odd idx strings new, should get back transient string ids for those
    std::vector<std::string> strings;
    std::vector<int32_t> string_ids(g_op_count);
    strings.reserve(g_op_count);
    for (int i = 0; i < g_op_count; ++i) {
      if (i % 2 == 0) {
        strings.emplace_back(std::to_string(i));
      } else {
        strings.emplace_back(std::to_string(g_op_count * 4 + i));
      }
    }

    for (int i = 0; i < g_op_count; ++i) {
      string_ids[i] = string_dict_proxy.getOrAddTransient(strings[i]);
    }

    for (int i = 0; i < g_op_count; ++i) {
      if (i % 2 == 0) {
        ASSERT_EQ(std::to_string(string_ids[i]), strings[i]);
      } else {
        ASSERT_EQ(string_ids[i], -2 - (i / 2));
      }
    }
  }
}

TEST_F(StringDictionaryProxyTest, GetOrAddTransientBulk) {
  // Use existing dictionary from GetBulk
  const DictRef dict_ref(-1, 1);
  std::shared_ptr<StringDictionary> string_dict = std::make_shared<StringDictionary>(
      dict_ref, BASE_PATH1, false, true, g_cache_string_hash);
  StringDictionaryProxy string_dict_proxy(
      string_dict, test_source_dict_key, string_dict->storageEntryCount());
  {
    // First iteration is identical to first of the StringDictionary GetOrAddBulk test,
    // and results should be the same
    std::vector<std::string> strings;
    strings.reserve(g_op_count);
    for (int i = 0; i < g_op_count; ++i) {
      if (i % 2 == 0) {
        strings.emplace_back(std::to_string(i));
      } else {
        strings.emplace_back(std::to_string(i * -1));
      }
    }

    const auto string_ids = string_dict_proxy.getOrAddTransientBulk(strings);

    for (int i = 0; i < g_op_count; ++i) {
      if (i % 2 == 0) {
        ASSERT_EQ(std::to_string(string_ids[i]), strings[i]);
      } else {
        ASSERT_EQ(std::to_string(string_ids[i] * -1), strings[i]);
      }
    }
  }

  {
    // Now make the odd idx strings new, should get back transient string ids for those
    std::vector<std::string> strings;
    strings.reserve(g_op_count);
    for (int i = 0; i < g_op_count; ++i) {
      if (i % 2 == 0) {
        strings.emplace_back(std::to_string(i));
      } else {
        strings.emplace_back(std::to_string(g_op_count * 6 + i));
      }
    }

    const auto string_ids = string_dict_proxy.getOrAddTransientBulk(strings);

    for (int i = 0; i < g_op_count; ++i) {
      if (i % 2 == 0) {
        ASSERT_EQ(std::to_string(string_ids[i]), strings[i]);
      } else {
        ASSERT_EQ(string_ids[i], -2 - (i / 2));
      }
    }
  }
}

TEST_F(StringDictionaryProxyTest, GetTransientBulk) {
  // Use existing dictionary from GetBulk
  const DictRef dict_ref(-1, 1);
  std::shared_ptr<StringDictionary> string_dict = std::make_shared<StringDictionary>(
      dict_ref, BASE_PATH1, false, true, g_cache_string_hash);
  StringDictionaryProxy string_dict_proxy(
      string_dict, test_source_dict_key, string_dict->storageEntryCount());
  {
    // First iteration is identical to first of the StryingDictionaryProxy
    // GetOrAddTransientBulk test, and results should be the same
    std::vector<std::string> strings;
    strings.reserve(g_op_count);
    for (int i = 0; i < g_op_count; ++i) {
      if (i % 2 == 0) {
        strings.emplace_back(std::to_string(i));
      } else {
        strings.emplace_back(std::to_string(i * -1));
      }
    }

    const auto string_ids = string_dict_proxy.getTransientBulk(strings);

    for (int i = 0; i < g_op_count; ++i) {
      if (i % 2 == 0) {
        ASSERT_EQ(std::to_string(string_ids[i]), strings[i]);
      } else {
        ASSERT_EQ(std::to_string(string_ids[i] * -1), strings[i]);
      }
    }
  }
  {
    // Second iteration - even idxs exist, odd do not and should return INVALID_STR_ID
    std::vector<std::string> strings;
    strings.reserve(g_op_count);
    for (int i = 0; i < g_op_count; ++i) {
      if (i % 2 == 0) {
        strings.emplace_back(std::to_string(i));
      } else {
        strings.emplace_back(std::to_string(g_op_count * 8 + i));
      }
    }

    const auto string_ids = string_dict_proxy.getTransientBulk(strings);

    for (int i = 0; i < g_op_count; ++i) {
      if (i % 2 == 0) {
        ASSERT_EQ(std::to_string(string_ids[i]), strings[i]);
      } else {
        ASSERT_EQ(string_ids[i], StringDictionary::INVALID_STR_ID);
      }
    }
  }
}

TEST_F(StringDictionaryProxyTest, BuildIntersectionTranslationMapToOtherProxy) {
  // Use existing dictionary from GetBulk
  const DictRef dict_ref1(-1, 1);
  const DictRef dict_ref2(-1, 2);
  std::shared_ptr<StringDictionary> source_string_dict =
      std::make_shared<StringDictionary>(
          dict_ref1, BASE_PATH1, false, false, g_cache_string_hash);
  std::shared_ptr<StringDictionary> dest_string_dict = std::make_shared<StringDictionary>(
      dict_ref2, BASE_PATH2, false, false, g_cache_string_hash);

  // Prep: insert g_op_count strings into source_string_dict
  std::vector<int32_t> string_ids(g_op_count);
  std::vector<std::string> strings;
  strings.reserve(g_op_count);
  for (int i = 0; i < g_op_count; ++i) {
    strings.emplace_back(std::to_string(i));
  }
  source_string_dict->getOrAddBulk(strings, string_ids.data());

  {
    // First try to translate to empty dictionary.
    // Should get back all INVALID_STR_IDs
    std::shared_ptr<StringDictionaryProxy> source_string_dict_proxy =
        std::make_shared<StringDictionaryProxy>(source_string_dict,
                                                test_source_dict_key,
                                                source_string_dict->storageEntryCount());
    std::shared_ptr<StringDictionaryProxy> dest_string_dict_proxy =
        std::make_shared<StringDictionaryProxy>(
            dest_string_dict, test_dest_dict_key, dest_string_dict->storageEntryCount());
    const auto str_proxy_translation_map =
        source_string_dict_proxy->buildIntersectionTranslationMapToOtherProxy(
            dest_string_dict_proxy.get(), {});
    ASSERT_FALSE(str_proxy_translation_map.empty());
    const auto& translated_ids = str_proxy_translation_map.getVectorMap();
    const size_t num_ids = translated_ids.size() - 1;  // Subtract 1 for INVALID_STR_ID
    ASSERT_EQ(num_ids, source_string_dict_proxy->entryCount());
    for (size_t idx = 0; idx < num_ids; ++idx) {
      ASSERT_EQ(translated_ids[idx], StringDictionary::INVALID_STR_ID);
    }
  }

  {
    // Add transient entries to source proxy
    constexpr int32_t num_missing_ids{10};
    ASSERT_LE(num_missing_ids, g_op_count);
    const int32_t num_dest_strings{g_op_count - num_missing_ids};
    std::vector<int32_t> dest_string_ids(num_dest_strings);
    std::vector<std::string> dest_strings;
    dest_strings.reserve(num_dest_strings);
    for (int i = 0; i < num_dest_strings; ++i) {
      dest_strings.emplace_back(std::to_string(i));
    }
    dest_string_dict->getOrAddBulk(dest_strings, dest_string_ids.data());

    std::shared_ptr<StringDictionaryProxy> source_string_dict_proxy =
        std::make_shared<StringDictionaryProxy>(source_string_dict,
                                                test_source_dict_key,
                                                source_string_dict->storageEntryCount());
    std::shared_ptr<StringDictionaryProxy> dest_string_dict_proxy =
        std::make_shared<StringDictionaryProxy>(
            dest_string_dict, test_dest_dict_key, dest_string_dict->storageEntryCount());

    constexpr int32_t num_source_proxy_transient_ids{64};
    constexpr int32_t num_dest_proxy_transient_ids{32};
    int proxy_transient_start{g_op_count * 2};
    for (int i = proxy_transient_start;
         i < proxy_transient_start + num_source_proxy_transient_ids;
         ++i) {
      source_string_dict_proxy->getOrAddTransient(std::to_string(i));
    }
    for (int i = proxy_transient_start;
         i < proxy_transient_start + num_dest_proxy_transient_ids;
         ++i) {
      dest_string_dict_proxy->getOrAddTransient(std::to_string(i));
    }

    const auto str_proxy_translation_map =
        source_string_dict_proxy->buildIntersectionTranslationMapToOtherProxy(
            dest_string_dict_proxy.get(), {});
    ASSERT_FALSE(str_proxy_translation_map.empty());
    const auto& translated_ids = str_proxy_translation_map.getVectorMap();
    const size_t num_ids = translated_ids.size() - 1;  // Subtract 1 for INVALID_STR_ID
    ASSERT_EQ(num_ids, source_string_dict_proxy->entryCount());
    const int32_t start_source_id =
        source_string_dict_proxy->transientEntryCount() > 0
            ? (source_string_dict_proxy->transientEntryCount() + 1) * -1
            : 0;
    for (int32_t idx = 0; idx < static_cast<int32_t>(num_ids); ++idx) {
      const int32_t source_id = idx + start_source_id;
      if (source_id == -1 || source_id == 0) {
        continue;
      }
      const std::string source_string = source_string_dict_proxy->getString(source_id);
      const int32_t source_string_as_int = std::stoi(source_string);
      const bool should_be_missing =
          !((source_string_as_int >= 0 && source_string_as_int < num_dest_strings) ||
            (source_string_as_int >= (g_op_count * 2) &&
             source_string_as_int < (g_op_count * 2 + num_dest_proxy_transient_ids)));
      if (translated_ids[idx] != StringDictionary::INVALID_STR_ID) {
        ASSERT_FALSE(should_be_missing);
        const std::string dest_string =
            dest_string_dict_proxy->getString(translated_ids[idx]);
        ASSERT_EQ(source_string, dest_string);

      } else {
        ASSERT_TRUE(should_be_missing);
      }
    }
  }
}

TEST_F(StringDictionaryProxyTest, BuildUnionTranslationMapToEmptyProxy) {
  // Todo(todd): Migrate this and intersection translation tests to use
  // approach and methods in BuildUnionTranslationMapToPartialOverlapProxy
  const DictRef dict_ref1(-1, 1);
  const DictRef dict_ref2(-1, 2);
  std::shared_ptr<StringDictionary> source_string_dict =
      std::make_shared<StringDictionary>(
          dict_ref1, BASE_PATH1, false, false, g_cache_string_hash);
  std::shared_ptr<StringDictionary> dest_string_dict = std::make_shared<StringDictionary>(
      dict_ref2, BASE_PATH2, false, false, g_cache_string_hash);

  // Prep: insert g_op_count strings into source_string_dict
  std::vector<int32_t> string_ids(g_op_count);
  std::vector<std::string> strings;
  strings.reserve(g_op_count);
  for (int i = 0; i < g_op_count; ++i) {
    strings.emplace_back(std::to_string(i));
  }
  source_string_dict->getOrAddBulk(strings, string_ids.data());

  {
    // First try to union translate to empty dictionary.
    // All strings should end up as transient entries in
    // destination proxy
    std::shared_ptr<StringDictionaryProxy> source_string_dict_proxy =
        std::make_shared<StringDictionaryProxy>(source_string_dict,
                                                test_source_dict_key,
                                                source_string_dict->storageEntryCount());
    std::shared_ptr<StringDictionaryProxy> dest_string_dict_proxy =
        std::make_shared<StringDictionaryProxy>(
            dest_string_dict, test_dest_dict_key, dest_string_dict->storageEntryCount());
    const auto str_proxy_translation_map =
        source_string_dict_proxy->buildUnionTranslationMapToOtherProxy(
            dest_string_dict_proxy.get(), {});
    ASSERT_FALSE(str_proxy_translation_map.empty());
    ASSERT_EQ(str_proxy_translation_map.numUntranslatedStrings(), strings.size());
    const auto& translated_ids = str_proxy_translation_map.getVectorMap();
    const size_t num_ids = translated_ids.size();
    ASSERT_EQ(num_ids - 1UL /* for INVALID_STR_ID */,
              source_string_dict_proxy->entryCount());
    const auto domain_start = str_proxy_translation_map.domainStart();
    for (size_t idx = 0; idx < num_ids; ++idx) {
      const auto string_id = static_cast<int32_t>(idx) + domain_start;
      if (string_id == -1) {
        ASSERT_EQ(translated_ids[idx], StringDictionary::INVALID_STR_ID);
      } else {
        ASSERT_LT(translated_ids[idx], StringDictionary::INVALID_STR_ID);
        ASSERT_EQ(dest_string_dict_proxy->getString(translated_ids[idx]),
                  strings[string_id]);
      }
    }
  }
}

std::vector<std::string> add_strings_numeric_range(std::shared_ptr<StringDictionary> sd,
                                                   const size_t num_vals,
                                                   const int32_t start_val) {
  CHECK_GE(start_val, 0);
  const auto end_val = start_val + static_cast<int32_t>(num_vals);
  std::vector<std::string> strings(num_vals);
  for (int32_t int_val = start_val; int_val < end_val; ++int_val) {
    strings[int_val - start_val] = std::to_string(int_val);
  }
  std::vector<int32_t> string_ids(num_vals);
  sd->getOrAddBulk(strings, string_ids.data());
  sd->checkpoint();
  return strings;
}

std::vector<std::string> add_strings_numeric_range(StringDictionaryProxy& sdp,
                                                   const size_t num_vals,
                                                   const int32_t start_val) {
  CHECK_LE(start_val, -2);
  std::vector<std::string> strings(num_vals);
  const auto end_val = start_val - static_cast<int32_t>(num_vals);
  for (int32_t int_val = start_val; int_val > end_val; --int_val) {
    strings[start_val - int_val] = std::to_string(int_val);
  }
  sdp.getOrAddTransientBulk(strings);
  return strings;
}

size_t calc_expected_untranslated_strings(const size_t num_source_entries,
                                          const size_t num_dest_entries,
                                          const int32_t source_start_val,
                                          const int32_t dest_start_val) {
  const int32_t source_abs_min = std::abs(source_start_val);  // 0
  const int32_t source_abs_max =
      std::abs(source_start_val) + static_cast<int32_t>(num_source_entries);  // 10
  const int32_t dest_abs_min = std::abs(dest_start_val);                      // 7
  const int32_t dest_abs_max =
      std::abs(dest_start_val) + static_cast<int32_t>(num_dest_entries);  // 12
  return static_cast<size_t>(std::max(dest_abs_min - source_abs_min, 0) +
                             std::max(source_abs_max - dest_abs_max, 0));
}

void verify_translation(const StringDictionaryProxy& source_proxy,
                        const StringDictionaryProxy& dest_proxy,
                        const StringDictionaryProxy::IdMap& id_map,
                        const std::vector<std::string>& persisted_source_strings,
                        const std::vector<std::string>& transient_source_strings,
                        const std::vector<std::string>& persisted_dest_strings,
                        const std::vector<std::string>& transient_dest_strings,
                        const bool is_union) {
  std::unordered_set<std::string> dest_string_set;
  for (const auto& str : persisted_dest_strings) {
    ASSERT_TRUE(dest_string_set.insert(str).second);
  }
  for (const auto& str : transient_dest_strings) {
    ASSERT_TRUE(dest_string_set.insert(str).second);
  }
  for (const auto& persisted_source_str : persisted_source_strings) {
    const int32_t source_str_id = source_proxy.getIdOfString(persisted_source_str);
    ASSERT_GE(source_str_id, 0);
    const bool str_was_in_dest_proxy =
        dest_string_set.find(persisted_source_str) != dest_string_set.end();
    const auto translated_id = id_map[source_str_id];
    if (str_was_in_dest_proxy) {
      ASSERT_GE(translated_id, 0);
      const auto dest_str = dest_proxy.getString(translated_id);
      ASSERT_EQ(persisted_source_str, dest_str);
    } else {
      if (is_union) {
        ASSERT_LE(translated_id, -2);
        const auto dest_str = dest_proxy.getString(translated_id);
        ASSERT_EQ(persisted_source_str, dest_str);
      } else {
        ASSERT_EQ(translated_id, StringDictionary::INVALID_STR_ID);
      }
    }
  }
}

TEST_F(StringDictionaryProxyTest, BuildUnionTranslationMapToPartialOverlapProxy) {
  const DictRef dict_ref1(-1, 1);
  const DictRef dict_ref2(-1, 2);
  std::shared_ptr<StringDictionary> source_sd = std::make_shared<StringDictionary>(
      dict_ref1, BASE_PATH1, false, false, g_cache_string_hash);
  std::shared_ptr<StringDictionary> dest_sd = std::make_shared<StringDictionary>(
      dict_ref2, BASE_PATH2, false, false, g_cache_string_hash);

  constexpr size_t num_source_persisted_entries{10};
  constexpr size_t num_dest_persisted_entries{5};
  constexpr int32_t source_persisted_start_val{0};
  constexpr int32_t dest_persisted_start_val{7};

  constexpr size_t num_source_transient_entries{10};
  constexpr size_t num_dest_transient_entries{5};
  constexpr int32_t source_transient_start_val{-2};
  constexpr int32_t dest_transient_start_val{-9};
  const auto persisted_source_strings = add_strings_numeric_range(
      source_sd, num_source_persisted_entries, source_persisted_start_val);
  ASSERT_EQ(source_sd->storageEntryCount(), num_source_persisted_entries);

  const auto persisted_dest_strings = add_strings_numeric_range(
      dest_sd, num_dest_persisted_entries, dest_persisted_start_val);
  ASSERT_EQ(dest_sd->storageEntryCount(), num_dest_persisted_entries);

  StringDictionaryProxy source_sdp(
      source_sd, test_source_dict_key, source_sd->storageEntryCount());
  StringDictionaryProxy dest_sdp(
      dest_sd, test_dest_dict_key, dest_sd->storageEntryCount());
  const auto transient_source_strings = add_strings_numeric_range(
      source_sdp, num_source_transient_entries, source_transient_start_val);
  ASSERT_EQ(source_sdp.getDictKey(), test_source_dict_key);
  ASSERT_EQ(source_sdp.storageEntryCount(), num_source_persisted_entries);
  ASSERT_EQ(source_sdp.transientEntryCount(), num_source_transient_entries);

  const auto transient_dest_strings = add_strings_numeric_range(
      dest_sdp, num_dest_transient_entries, dest_transient_start_val);
  ASSERT_EQ(dest_sdp.getDictKey(), test_dest_dict_key);
  ASSERT_EQ(dest_sdp.storageEntryCount(), num_dest_persisted_entries);
  ASSERT_EQ(dest_sdp.transientEntryCount(), num_dest_transient_entries);

  const auto id_map = source_sdp.buildUnionTranslationMapToOtherProxy(&dest_sdp, {});
  const size_t expected_num_untranslated_strings =
      calc_expected_untranslated_strings(num_source_persisted_entries,
                                         num_dest_persisted_entries,
                                         source_persisted_start_val,
                                         dest_persisted_start_val) +
      calc_expected_untranslated_strings(num_source_transient_entries,
                                         num_dest_transient_entries,
                                         source_transient_start_val,
                                         dest_transient_start_val);
  ASSERT_EQ(id_map.size(),
            num_source_persisted_entries + num_source_transient_entries +
                1UL /* slot for INVALID_STR_ID */);
  ASSERT_EQ(id_map.numNonTransients(), num_source_persisted_entries);
  ASSERT_EQ(id_map.numTransients(), num_source_transient_entries);
  ASSERT_EQ(id_map.numUntranslatedStrings(), expected_num_untranslated_strings);

  verify_translation(source_sdp,
                     dest_sdp,
                     id_map,
                     persisted_source_strings,
                     transient_source_strings,
                     persisted_dest_strings,
                     transient_dest_strings,
                     true);
}

TEST_F(StringDictionaryTest, TransientUnion) {
  using namespace std::literals;  // for sv suffix

  std::string const sd_lhs_path = std::string(BASE_PATH) + "/sd_lhs";
  std::string const sd_rhs_path = std::string(BASE_PATH) + "/sd_rhs";
  mkdir(sd_lhs_path.c_str(), 0755);
  mkdir(sd_rhs_path.c_str(), 0755);

  dict_ref_t const dict_ref_lhs(100, 10);
  auto sd_lhs = std::make_shared<StringDictionary>(
      dict_ref_lhs, sd_lhs_path, false, true, g_cache_string_hash);
  sd_lhs->getOrAdd("a");  // id = 0
  sd_lhs->getOrAdd("b");  // id = 1
  sd_lhs->getOrAdd("c");  // id = 2
  sd_lhs->getOrAdd("d");  // id = 3
  sd_lhs->getOrAdd("e");  // id = 4

  dict_ref_t const dict_ref_rhs(100, 20);
  auto sd_rhs = std::make_shared<StringDictionary>(
      dict_ref_rhs, sd_rhs_path, false, true, g_cache_string_hash);
  sd_rhs->getOrAdd("c");  // id = 0
  sd_rhs->getOrAdd("d");  // id = 1
  sd_rhs->getOrAdd("e");  // id = 2
  sd_rhs->getOrAdd("f");  // id = 3
  sd_rhs->getOrAdd("g");  // id = 4
  sd_rhs->getOrAdd("h");  // id = 5
  sd_rhs->getOrAdd("i");  // id = 6

  {
    // TODO cleanup redundancy of setting SD id here.
    StringDictionaryProxy sdp_lhs(
        sd_lhs, {dict_ref_lhs.dbId, dict_ref_lhs.dictId}, sd_lhs->storageEntryCount());
    sdp_lhs.getOrAddTransient("t0"sv);  // id = -2
    StringDictionaryProxy sdp_rhs(
        sd_rhs, {dict_ref_rhs.dbId, dict_ref_rhs.dictId}, sd_rhs->storageEntryCount());
    sdp_rhs.getOrAddTransient("t0"sv);  // id = -2
    sdp_rhs.getOrAddTransient("t1"sv);  // id = -3
    auto const id_map = sdp_lhs.transientUnion(sdp_rhs);
    // Expected output:
    // source_domain_min_ = -3 = -1 - number of transients in sdp_rhs
    // t1 -3 (1st transient added to lhs when calling transientUnion())
    // t0 -2 (exising transient id in sd_lhs)
    //    -1 (There is always at least one -1 so that id=-1 maps to -1)
    // c   2 (existing id in sd_lhs)
    // d   3 (existing id in sd_lhs)
    // e   4 (existing id in sd_lhs)
    // f  -4 (2nd transient added to lhs when calling transientUnion())
    // g  -5 (3rd transient added to lhs when calling transientUnion())
    // h  -6 (4th transient added to lhs when calling transientUnion())
    // i  -7 (5th transient added to lhs when calling transientUnion())
    //           rhs id(-3 -2 -1 0 1 2  3  4  5  6)
    // translation_map_(-3 -2 -1 2 3 4 -4 -5 -6 -7)
    ASSERT_EQ("IdMap(offset_(3) vector_map_(-3 -2 -1 2 3 4 -4 -5 -6 -7))",
              boost::lexical_cast<std::string>(id_map));
    ASSERT_EQ(0, sdp_lhs.getIdOfString("a"));
    ASSERT_EQ(1, sdp_lhs.getIdOfString("b"));
    ASSERT_EQ(2, sdp_lhs.getIdOfString("c"));
    ASSERT_EQ(3, sdp_lhs.getIdOfString("d"));
    ASSERT_EQ(4, sdp_lhs.getIdOfString("e"));
    ASSERT_EQ(-2, sdp_lhs.getIdOfString("t0"));
    ASSERT_EQ(-3, sdp_lhs.getIdOfString("t1"));
    ASSERT_EQ(-4, sdp_lhs.getIdOfString("f"));
    ASSERT_EQ(-5, sdp_lhs.getIdOfString("g"));
    ASSERT_EQ(-6, sdp_lhs.getIdOfString("h"));
    ASSERT_EQ(-7, sdp_lhs.getIdOfString("i"));
  }

  {  // Swap sd_lhs <-> sd_rhs
    StringDictionaryProxy sdp_lhs(
        sd_rhs, {dict_ref_lhs.dbId, dict_ref_lhs.dictId}, sd_rhs->storageEntryCount());
    sdp_lhs.getOrAddTransient("t0"sv);
    StringDictionaryProxy sdp_rhs(
        sd_lhs, {dict_ref_rhs.dbId, dict_ref_rhs.dictId}, sd_lhs->storageEntryCount());
    sdp_rhs.getOrAddTransient("t0"sv);
    sdp_rhs.getOrAddTransient("t1"sv);
    auto const id_map = sdp_lhs.transientUnion(sdp_rhs);
    // Expected output:
    // source_domain_min_ = -3 = -1 - number of transients in sdp_rhs
    // t1 -3 (1st transient added to lhs when calling transientUnion())
    // t0 -2 (existing transient id in sd_lhs)
    //    -1 (There is always at least one -1 so that id=-1 maps to -1)
    // a  -4 (2nd transient added to lhs when calling transientUnion())
    // b  -5 (3rd transient added to lhs when calling transientUnion())
    // c   0 (existing id in sd_rhs)
    // d   1 (existing id in sd_rhs)
    // e   2 (existing id in sd_rhs)
    // translation_map_(-3 -2 -1 -4 -5 0 1 2)
    ASSERT_EQ("IdMap(offset_(3) vector_map_(-3 -2 -1 -4 -5 0 1 2))",
              boost::lexical_cast<std::string>(id_map));
    ASSERT_EQ(-2, sdp_lhs.getIdOfString("t0"));
    ASSERT_EQ(-3, sdp_lhs.getIdOfString("t1"));
    ASSERT_EQ(-4, sdp_lhs.getIdOfString("a"));
    ASSERT_EQ(-5, sdp_lhs.getIdOfString("b"));
    ASSERT_EQ(0, sdp_lhs.getIdOfString("c"));
    ASSERT_EQ(1, sdp_lhs.getIdOfString("d"));
    ASSERT_EQ(2, sdp_lhs.getIdOfString("e"));
    ASSERT_EQ(3, sdp_lhs.getIdOfString("f"));
    ASSERT_EQ(4, sdp_lhs.getIdOfString("g"));
    ASSERT_EQ(5, sdp_lhs.getIdOfString("h"));
    ASSERT_EQ(6, sdp_lhs.getIdOfString("i"));
  }
}

TEST_F(StringDictionaryProxyTest, StringOpTranslationMapRangeCoversTranslatedIds) {
  const DictRef dict_ref(-1, 6);
  auto dictionary =
      std::make_shared<StringDictionary>(dict_ref, "", true, false, g_cache_string_hash);
  const std::vector<std::string> strings{"13-555", "31-555", "13-777", "a", "13"};
  std::vector<int32_t> string_ids(strings.size());
  dictionary->getOrAddBulk(strings, string_ids.data());

  const auto make_substring_op = [](const int64_t start_value,
                                    const int64_t length_value) {
    Datum start;
    start.bigintval = start_value;
    Datum length;
    length.bigintval = length_value;
    return StringOps_Namespace::StringOps({StringOps_Namespace::StringOpInfo(
        SqlStringOpKind::SUBSTRING,
        SQLTypeInfo(kTEXT),
        {{1, {kBIGINT, start}}, {2, {kBIGINT, length}}})});
  };
  // The range must be exactly the span of the translated ids that are not null.
  const auto expect_tight_range = [&](const auto& id_map) {
    bool has_translated_id = false;
    int32_t min_id{0};
    int32_t max_id{0};
    for (size_t i = 0; i < strings.size(); ++i) {
      const auto id = id_map[i];
      ASSERT_NE(StringDictionary::INVALID_STR_ID, id);
      if (id == inline_int_null_value<int32_t>()) {
        continue;
      }
      min_id = has_translated_id ? std::min(min_id, id) : id;
      max_id = has_translated_id ? std::max(max_id, id) : id;
      has_translated_id = true;
    }
    EXPECT_EQ(has_translated_id ? min_id : 0, id_map.rangeStart());
    EXPECT_EQ(has_translated_id ? max_id + 1 : 0, id_map.rangeEnd());
  };

  ScopeGuard restore = [old = g_enable_fast_string_op_translation] {
    g_enable_fast_string_op_translation = old;
  };
  g_enable_fast_string_op_translation = false;
  StringDictionaryProxy default_proxy(
      dictionary, dict_ref, dictionary->storageEntryCount());
  const auto default_map = default_proxy.buildUnionTranslationMapToOtherProxy(
      &default_proxy, make_substring_op(50, 3));
  EXPECT_EQ(inline_int_null_value<int32_t>(), default_map[0]);
  EXPECT_EQ(0, default_map.rangeStart());
  EXPECT_EQ(static_cast<int32_t>(strings.size()), default_map.rangeEnd());

  g_enable_fast_string_op_translation = true;
  // Transient and persisted results, with no nulls.
  StringDictionaryProxy all_translated_proxy(
      dictionary, dict_ref, dictionary->storageEntryCount());
  const auto all_translated_map =
      all_translated_proxy.buildUnionTranslationMapToOtherProxy(&all_translated_proxy,
                                                                make_substring_op(1, 2));
  EXPECT_EQ(string_ids.back(), all_translated_map[0]);
  EXPECT_LT(all_translated_map[1], StringDictionary::INVALID_STR_ID);
  expect_tight_range(all_translated_map);

  // Strings that the operation maps to null do not widen the range.
  StringDictionaryProxy some_null_proxy(
      dictionary, dict_ref, dictionary->storageEntryCount());
  const auto some_null_map = some_null_proxy.buildUnionTranslationMapToOtherProxy(
      &some_null_proxy, make_substring_op(5, 3));
  EXPECT_EQ(inline_int_null_value<int32_t>(), some_null_map[3]);
  expect_tight_range(some_null_map);

  // No translated ids at all gives an empty range.
  StringDictionaryProxy all_null_proxy(
      dictionary, dict_ref, dictionary->storageEntryCount());
  const auto all_null_map = all_null_proxy.buildUnionTranslationMapToOtherProxy(
      &all_null_proxy, make_substring_op(50, 3));
  EXPECT_EQ(0, all_null_map.rangeStart());
  EXPECT_EQ(0, all_null_map.rangeEnd());
  expect_tight_range(all_null_map);

  // Separate dictionaries: repeated persisted output, new transient, and SQL NULL.
  const DictRef dest_ref(-1, 7);
  auto dest =
      std::make_shared<StringDictionary>(dest_ref, "", true, false, g_cache_string_hash);
  const int32_t three = dest->getOrAdd("3");
  dest->getOrAdd("unused");
  for (bool fast : {false, true}) {
    g_enable_fast_string_op_translation = fast;
    StringDictionaryProxy source(dictionary, dict_ref, dictionary->storageEntryCount());
    StringDictionaryProxy target(dest, dest_ref, dest->storageEntryCount());
    const auto map =
        source.buildUnionTranslationMapToOtherProxy(&target, make_substring_op(2, 1));
    EXPECT_EQ(three, map[0]);
    ASSERT_LT(map[1], StringDictionary::INVALID_STR_ID);
    ASSERT_NE(inline_int_null_value<int32_t>(), map[1]);
    EXPECT_EQ("1", target.getString(map[1]));
    EXPECT_EQ(three, map[2]);
    EXPECT_EQ(inline_int_null_value<int32_t>(), map[3]);
    EXPECT_EQ(three, map[4]);
    EXPECT_EQ(map[1], map.rangeStart());
    EXPECT_EQ(fast ? three + 1 : static_cast<int32_t>(dest->storageEntryCount()),
              map.rangeEnd());
  }
}

TEST_F(StringDictionaryProxyTest, SortedPermutation) {
  const DictRef dict_ref(-1, 1);
  std::shared_ptr<StringDictionary> string_dict = std::make_shared<StringDictionary>(
      dict_ref, BASE_PATH1, false, false, g_cache_string_hash);

  const int reduced_op_count{
      g_op_count /
      4};  // Lower op count to keep test fast, was ~10 seconds on full g_op_count
  std::vector<std::string> strings(reduced_op_count);
  size_t num_digits = get_num_digits(reduced_op_count);
  for (int i = 0; i < reduced_op_count; ++i) {
    strings[i] = left_zero_pad(i, num_digits);
  }

  std::vector<int32_t> string_ids(reduced_op_count);
  string_dict->getOrAddBulk(strings, string_ids.data());

  // Now make proxy from dictionary
  StringDictionaryProxy string_dict_proxy(
      string_dict, test_source_dict_key, string_dict->storageEntryCount());

  // now shuffle the vector above
  std::random_device rd;
  std::mt19937 twister(rd());  // mersenne_twister
  std::shuffle(strings.begin(), strings.end(), twister);

  //// now get the string ids for the shuffled strings
  auto shuffled_string_ids = string_dict_proxy.getTransientBulk(strings);
  CHECK_EQ(shuffled_string_ids.size(), static_cast<size_t>(reduced_op_count));
  EXPECT_FALSE(string_dict_proxy.isSortedPermutationCacheComplete());

  SortedStringPermutation sorted_string_permutation =
      string_dict_proxy.getSortedPermutation(false);  // false is for sort descending
  EXPECT_TRUE(string_dict_proxy.isSortedPermutationCacheComplete());

  std::sort(
      shuffled_string_ids.begin(), shuffled_string_ids.end(), sorted_string_permutation);

  for (int i = 0; i < reduced_op_count; ++i) {
    CHECK_EQ(i, shuffled_string_ids[i]);
  }
}

TEST_F(StringDictionaryProxyTest, ParallelSortedPermutationMatchesSerialUtf8) {
  ScopeGuard reset_parallel_mode = [original = g_enable_stringdict_parallel_sort] {
    g_enable_stringdict_parallel_sort = original;
  };

  constexpr size_t string_count{16384};
  const auto num_digits = get_num_digits(string_count);
  std::vector<std::string> strings;
  strings.reserve(string_count);
  for (size_t i = 0; i < string_count; ++i) {
    const auto suffix = left_zero_pad(i, num_digits);
    switch (i % 4) {
      case 0:
        strings.emplace_back("ascii-" + suffix);
        break;
      case 1:
        strings.emplace_back(std::string{u8"\u00e9clair-"} + suffix);
        break;
      case 2:
        strings.emplace_back(std::string{u8"\u6771\u4eac-"} + suffix);
        break;
      default:
        strings.emplace_back(std::string{u8"\u03a9mega-"} + suffix);
        break;
    }
  }

  const auto sorted_strings = [&](const std::string& path, const bool parallel) {
    g_enable_stringdict_parallel_sort = parallel;
    const DictRef dict_ref(-1, parallel ? 3 : 2);
    auto string_dict = std::make_shared<StringDictionary>(
        dict_ref, path, false, false, g_cache_string_hash);
    std::vector<int32_t> string_ids(strings.size());
    string_dict->getOrAddBulk(strings, string_ids.data());
    StringDictionaryProxy string_dict_proxy(
        string_dict, test_source_dict_key, string_dict->storageEntryCount());
    const auto permutation = string_dict_proxy.getSortedPermutation(false);
    std::sort(string_ids.begin(), string_ids.end(), permutation);

    std::vector<std::string> result;
    result.reserve(string_ids.size());
    for (const auto string_id : string_ids) {
      result.push_back(string_dict_proxy.getString(string_id));
    }
    return result;
  };

  const auto serial_strings = sorted_strings(BASE_PATH1, false);
  const auto parallel_strings = sorted_strings(BASE_PATH2, true);
  EXPECT_EQ(serial_strings, parallel_strings);
}

void create_directory_if_not_exists(const std::string& path) {
  // Up to caller to catch any exceptions
  std::filesystem::path fs_path(path);
  if (!(std::filesystem::exists(path))) {
    std::filesystem::create_directory(path);
  }
}

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);

  namespace po = boost::program_options;
  po::options_description desc("Options");

  // these two are here to allow passing correctly google testing parameters
  desc.add_options()("gtest_list_tests", "list all test");
  desc.add_options()("gtest_filter", "filters tests, use --help for details");

  desc.add_options()("enable-string-dict-hash-cache",
                     po::value<bool>(&g_cache_string_hash)
                         ->default_value(g_cache_string_hash)
                         ->implicit_value(true),
                     "Cache string hash values in string dictionaries during import.");

  desc.add_options()("string-dictionary-size",
                     po::value<int>(&g_op_count)->default_value(g_op_count),
                     "The size of string dictionaries used during the test");

  logger::LogOptions log_options(argv[0]);
  log_options.severity_ = logger::Severity::FATAL;
  log_options.set_options();  // update default values
  desc.add(log_options.get_options());

  po::variables_map vm;
  po::store(po::command_line_parser(argc, argv).options(desc).run(), vm);
  po::notify(vm);

  try {
    create_directory_if_not_exists(BASE_PATH1);
    create_directory_if_not_exists(BASE_PATH2);
  } catch (std::exception& error) {
    LOG(FATAL) << "Could not create string dictionary directories.";
  }

  ScopeGuard reset = [orig = g_llm_transform_max_num_unique_value] {
    g_llm_transform_max_num_unique_value = orig;
  };
  g_llm_transform_max_num_unique_value = std::numeric_limits<int64_t>::max();

  int err{0};
  try {
    err = RUN_ALL_TESTS();
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
  }
  return err;
}
