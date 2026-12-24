/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "StringOps.h"
#include "Shared/base64.h"
#include "Shared/toString.h"

#include "cpr/cpr.h"
#include "cpr/error.h"

#include <curl/curl.h>
#include <curl/curlver.h>
#include <rapidjson/document.h>
#include <rapidjson/error/en.h>
#include <rapidjson/stringbuffer.h>
#include <rapidjson/writer.h>
#include <boost/algorithm/string/predicate.hpp>

std::string g_heavyiq_url;
int32_t g_llm_transform_call_timeout_ms{60000};

namespace StringOps_Namespace {

boost::regex StringOp::generateRegex(const std::string& op_name,
                                     const std::string& regex_pattern,
                                     const std::string& regex_params,
                                     const bool supports_sub_matches) {
  bool is_case_sensitive = false;
  bool is_case_insensitive = false;

  for (const auto& c : regex_params) {
    switch (c) {
      case 'c':
        is_case_sensitive = true;
        break;
      case 'i':
        is_case_insensitive = true;
        break;
      case 'e': {
        if (!supports_sub_matches) {
          throw std::runtime_error(op_name +
                                   " does not support 'e' (sub-matches) option.");
        }
        // We use e to set sub-expression group in a separate initializer
        // but need to have this entry to not error on the default path
        break;
      }
      default: {
        if (supports_sub_matches) {
          throw std::runtime_error("Unrecognized regex parameter for " + op_name +
                                   ", expected either 'c' 'i', or 'e'.");
        }
        throw std::runtime_error("Unrecognized regex parameter for " + op_name +
                                 ", expected either 'c' or 'i'.");
      }
    }
  }
  if (!is_case_sensitive && !is_case_insensitive) {
    throw std::runtime_error(op_name +
                             " params must either specify case-sensitivity ('c') or "
                             "case-insensitivity ('i').");
  }
  if (is_case_sensitive && is_case_insensitive) {
    throw std::runtime_error(op_name +
                             " params cannot specify both case-sensitivity ('c') and "
                             "case-insensitivity ('i').");
  }
  if (is_case_insensitive) {
    return boost::regex(regex_pattern,
                        boost::regex_constants::extended |
                            boost::regex_constants::optimize |
                            boost::regex_constants::icase);
  } else {
    return boost::regex(
        regex_pattern,
        boost::regex_constants::extended | boost::regex_constants::optimize);
  }
}

NullableStrType TryStringCast::operator()(const std::string& str) const {
  UNREACHABLE() << "Invalid string output for TryStringCast";
  return NullableStrType();
}

Datum TryStringCast::numericEval(const std::string_view str) const {
  if (str.empty()) {
    return NullDatum(return_ti_);
  }
  // Need to make copy for now b/c StringToDatum can mod SQLTypeInfo arg
  SQLTypeInfo return_ti(return_ti_);
  try {
    return StringToDatum(str, return_ti);
  } catch (std::runtime_error& e) {
    return NullDatum(return_ti);
  }
}

NullableStrType Position::operator()(const std::string& str) const {
  UNREACHABLE() << "Invalid string output for Position";
  return {};
}

Datum Position::numericEval(const std::string_view str) const {
  if (str.empty()) {
    return NullDatum(return_ti_);
  } else {
    const int64_t str_len = str.size();
    const int64_t wrapped_start = start_ >= 0 ? start_ : str_len + start_;
    Datum return_datum;
    const auto search_index = str.find(search_str_, wrapped_start);
    if (search_index == std::string::npos) {
      return_datum.bigintval = 0;
    } else {
      return_datum.bigintval = static_cast<int64_t>(search_index) + 1;
    }
    return return_datum;
  }
}

// Prefix length to consider for the Jaro-Winkler score.
constexpr int winkler_k_prefix_length = 4;

// Scaling factor for the adjustment of the score.
constexpr double winkler_k_scaling_factor = 0.1;

double compute_jaro_score(std::string_view s1, std::string_view s2) {
  int s1_len = s1.size();
  int s2_len = s2.size();

  if (s1_len == 0 || s2_len == 0) {
    return 0.0;
  }

  int match_distance = std::max(s1_len, s2_len) / 2 - 1;
  std::vector<bool> s1_match(s1_len, false);
  std::vector<bool> s2_match(s2_len, false);

  int matches = 0;
  int transpositions = 0;

  for (int i = 0; i < s1_len; ++i) {
    int start = std::max(0, i - match_distance);
    int end = std::min(i + match_distance + 1, s2_len);

    for (int j = start; j < end; ++j) {
      if (s2_match[j]) {
        continue;
      }
      if (s1[i] != s2[j]) {
        continue;
      }
      s1_match[i] = true;
      s2_match[j] = true;
      ++matches;
      break;
    }
  }

  if (matches == 0) {
    return 0.0;
  }

  int k = 0;
  for (int i = 0; i < s1_len; ++i) {
    if (!s1_match[i]) {
      continue;
    }
    while (!s2_match[k]) {
      ++k;
    }
    if (s1[i] != s2[k]) {
      ++transpositions;
    }
    ++k;
  }

  double score = ((matches / (double)s1_len) + (matches / (double)s2_len) +
                  ((matches - transpositions / 2.0) / matches)) /
                 3.0;

  return score;
}

double compute_jaro_winkler_score(std::string_view s1, std::string_view s2) {
  double jaro_score = compute_jaro_score(s1, s2);

  int l = 0;
  int n = std::min({static_cast<int>(s1.size()),
                    static_cast<int>(s2.size()),
                    winkler_k_prefix_length});

  for (; l < n; ++l) {
    if (s1[l] != s2[l]) {
      break;
    }
  }

  double winkler_adjustment = l * winkler_k_scaling_factor * (1 - jaro_score);
  double jaro_winkler_score = jaro_score + winkler_adjustment;

  return jaro_winkler_score * 100;
}

NullableStrType JarowinklerSimilarity::operator()(const std::string& str) const {
  UNREACHABLE() << "Invalid string output for Jarowinkler Similarity";
  return {};
}

Datum JarowinklerSimilarity::numericEval(const std::string_view str) const {
  if (str.empty()) {
    return NullDatum(return_ti_);
  }
  const double jaro_winkler_score = compute_jaro_winkler_score(str, str_literal_);
  Datum return_datum;
  return_datum.bigintval = static_cast<int64_t>(std::round(jaro_winkler_score));
  return return_datum;
}

Datum JarowinklerSimilarity::numericEval(const std::string_view str1,
                                         const std::string_view str2) const {
  if (str1.empty() || str2.empty()) {
    return NullDatum(return_ti_);
  }
  const double jaro_winkler_score = compute_jaro_winkler_score(str1, str2);
  Datum return_datum;
  return_datum.bigintval = static_cast<int64_t>(std::round(jaro_winkler_score));
  return return_datum;
}

// int64_t compute_levenshtein_distance(std::string_view s1, std::string_view s2) {
//   const size_t len1 = s1.size(), len2 = s2.size();
//   std::vector<std::vector<size_t>> d(len1 + 1, std::vector<size_t>(len2 + 1));
//
//   d[0][0] = 0;
//   for (size_t i = 1; i <= len1; ++i) {
//     d[i][0] = i;
//   }
//   for (size_t i = 1; i <= len2; ++i) {
//     d[0][i] = i;
//   }
//
//   for (size_t i = 1; i <= len1; ++i) {
//     for (size_t j = 1; j <= len2; ++j) {
//       d[i][j] = std::min({d[i - 1][j] + 1,
//                           d[i][j - 1] + 1,
//                           d[i - 1][j - 1] + (s1[i - 1] == s2[j - 1] ? 0 : 1)});
//     }
//   }
//
//   return d[len1][len2];
// }

template <typename T>
T compute_levenshtein_distance_template(std::string_view s1, std::string_view s2) {
  const size_t len1 = s1.size(), len2 = s2.size();
  std::vector<std::vector<T>> d(len1 + 1, std::vector<T>(len2 + 1));

  d[0][0] = 0;
  for (size_t i = 1; i <= len1; ++i) {
    d[i][0] = i;
  }
  for (size_t i = 1; i <= len2; ++i) {
    d[0][i] = i;
  }

  for (size_t i = 1; i <= len1; ++i) {
    for (size_t j = 1; j <= len2; ++j) {
      d[i][j] = std::min({d[i - 1][j] + 1,
                          d[i][j - 1] + 1,
                          d[i - 1][j - 1] + (s1[i - 1] == s2[j - 1] ? 0 : 1)});
    }
  }

  return d[len1][len2];
}

int64_t compute_levenshtein_distance(std::string_view s1, std::string_view s2) {
  const size_t max_len = std::max(s1.size(), s2.size());

  if (max_len < 256) {
    return compute_levenshtein_distance_template<uint8_t>(s1, s2);
  } else if (max_len < 65536) {
    return compute_levenshtein_distance_template<uint16_t>(s1, s2);
  } else if (max_len < std::numeric_limits<uint32_t>::max()) {
    return compute_levenshtein_distance_template<uint32_t>(s1, s2);
  } else {
    return compute_levenshtein_distance_template<uint64_t>(s1, s2);
  }
}

NullableStrType LevenshteinDistance::operator()(const std::string& str) const {
  UNREACHABLE() << "Invalid string output for Levenshtein Distance";
  return {};
}

Datum LevenshteinDistance::numericEval(const std::string_view str) const {
  if (str.empty()) {
    return NullDatum(return_ti_);
  }
  const double levenshtein_distance = compute_levenshtein_distance(str, str_literal_);
  Datum return_datum;
  return_datum.bigintval = static_cast<int64_t>(std::round(levenshtein_distance));
  return return_datum;
}

Datum LevenshteinDistance::numericEval(const std::string_view str1,
                                       const std::string_view str2) const {
  if (str1.empty() || str2.empty()) {
    return NullDatum(return_ti_);
  }
  const double levenshtein_distance = compute_levenshtein_distance(str1, str2);
  Datum return_datum;
  return_datum.bigintval = static_cast<int64_t>(std::round(levenshtein_distance));
  return return_datum;
}

NullableStrType Hash::operator()(const std::string& str) const {
  UNREACHABLE() << "Invalid string output for Hash";
  return {};
}

Datum Hash::numericEval(const std::string_view str) const {
  if (str.empty()) {
    return NullDatum(return_ti_);
  } else {
    // This hash algorithm matches the one used by the front end
    // Hence the 53-bit limit (as that's the max of JS integers)
    // Original code from https://stackoverflow.com/a/52171480
    const uint32_t seed = static_cast<uint32_t>(seed_ & 0xFFFFFFFFu);
    uint32_t h1 = 0xdeadbeef ^ seed;
    uint32_t h2 = 0x41c6ce57 ^ seed;
    for (char ch : str) {
      h1 = (h1 ^ static_cast<uint32_t>(ch)) * 2654435761u;
      h2 = (h2 ^ static_cast<uint32_t>(ch)) * 1597334677u;
    }
    h1 = (h1 ^ (h1 >> 16)) * 2246822507u;
    h1 = h1 ^ ((h2 ^ (h2 >> 13)) * 3266489909u);
    h2 = (h2 ^ (h2 >> 16)) * 2246822507u;
    h2 = h2 ^ ((h1 ^ (h1 >> 13)) * 3266489909u);
    const uint64_t result53 =
        (static_cast<uint64_t>(h2 & 0x1FFFFFu) << 32) | static_cast<uint64_t>(h1);
    Datum return_datum;
    return_datum.bigintval = static_cast<int64_t>(result53);
    return return_datum;
  }
}

namespace {
NullableStrType case_result(std::string value, const StringOpInfo& op) {
  if (value.empty() && !isNullableCaseTransform(op.getOpKind(), op.getReturnType())) {
    return {};
  }
  return NullableStrType::present(std::move(value));
}
}  // namespace

NullableStrType Lower::operator()(const std::string& str) const {
  std::string output_str(str);
  std::transform(
      output_str.begin(), output_str.end(), output_str.begin(), [](unsigned char c) {
        return std::tolower(c);
      });
  return case_result(std::move(output_str), getOpInfo());
}

NullableStrType Upper::operator()(const std::string& str) const {
  std::string output_str(str);
  std::transform(
      output_str.begin(), output_str.end(), output_str.begin(), [](unsigned char c) {
        return std::toupper(c);
      });
  return case_result(std::move(output_str), getOpInfo());
}

NullableStrType InitCap::operator()(const std::string& str) const {
  std::string output_str(str);
  bool last_char_whitespace = true;  // Beginning of string counts as whitespace
  for (auto& c : output_str) {
    if (isspace(c) || delimiter_bitmap_[reinterpret_cast<const uint8_t&>(c)]) {
      last_char_whitespace = true;
      continue;
    }
    if (last_char_whitespace) {
      c = toupper(c);
      last_char_whitespace = false;
    } else {
      c = tolower(c);
    }
  }
  return output_str;
}

NullableStrType Reverse::operator()(const std::string& str) const {
  const std::string reversed_str = std::string(str.rbegin(), str.rend());
  return reversed_str;
}

NullableStrType Repeat::operator()(const std::string& str) const {
  std::string repeated_str;
  repeated_str.reserve(str.size() * n_);
  for (size_t r = 0; r < n_; ++r) {
    repeated_str += str;
  }
  return repeated_str;
}

NullableStrType Concat::operator()(const std::string& str) const {
  return reverse_order_ ? str_literal_ + str : str + str_literal_;
}

NullableStrType Concat::operator()(const std::string& str1,
                                   const std::string& str2) const {
  return str1 + str2;
}

NullableStrType Pad::operator()(const std::string& str) const {
  return pad_mode_ == Pad::PadMode::LEFT ? lpad(str) : rpad(str);
}

std::string Pad::lpad(const std::string& str) const {
  const auto str_len = str.size();
  const size_t chars_to_fill = str_len < padded_length_ ? padded_length_ - str_len : 0UL;
  if (chars_to_fill == 0UL) {
    return str.substr(0, padded_length_);
  }
  // If here we need to add characters from the padding_string_
  // to fill the difference between str_len and padded_length_
  if (padding_string_length_ == 1UL) {
    return std::string(chars_to_fill, padding_char_) + str;
  }

  std::string fitted_padding_str;
  fitted_padding_str.reserve(chars_to_fill);
  for (size_t i = 0; i < chars_to_fill; ++i) {
    fitted_padding_str.push_back(padding_string_[i % padding_string_length_]);
  }
  return fitted_padding_str + str;
}

std::string Pad::rpad(const std::string& str) const {
  const auto str_len = str.size();
  const size_t chars_to_fill = str_len < padded_length_ ? padded_length_ - str_len : 0UL;
  if (chars_to_fill == 0UL) {
    return str.substr(str_len - padded_length_, std::string::npos);
  }
  // If here we need to add characters from the padding_string_
  // to fill the difference between str_len and padded_length_
  if (padding_string_length_ == 1UL) {
    return str + std::string(chars_to_fill, padding_char_);
  }

  std::string fitted_padding_str;
  fitted_padding_str.reserve(chars_to_fill);
  for (size_t i = 0; i < chars_to_fill; ++i) {
    fitted_padding_str.push_back(padding_string_[i % padding_string_length_]);
  }
  return str + fitted_padding_str;
}

Pad::PadMode Pad::op_kind_to_pad_mode(const SqlStringOpKind op_kind) {
  switch (op_kind) {
    case SqlStringOpKind::LPAD:
      return PadMode::LEFT;
    case SqlStringOpKind::RPAD:
      return PadMode::RIGHT;
    default:
      UNREACHABLE();
      // Not reachable, but make compiler happy
      return PadMode::LEFT;
  };
}

NullableStrType Trim::operator()(const std::string& str) const {
  const auto str_len = str.size();
  size_t trim_begin = 0;
  if (trim_mode_ == TrimMode::LEFT || trim_mode_ == TrimMode::BOTH) {
    while (trim_begin < str_len &&
           trim_char_bitmap_[reinterpret_cast<const uint8_t&>(str[trim_begin])]) {
      ++trim_begin;
    }
  }
  size_t trim_end = str_len - 1;
  if (trim_mode_ == TrimMode::RIGHT || trim_mode_ == TrimMode::BOTH) {
    while (trim_end > trim_begin &&
           trim_char_bitmap_[reinterpret_cast<const uint8_t&>(str[trim_end])]) {
      --trim_end;
    }
  }
  if (trim_begin == 0 && trim_end == str_len - 1) {
    return str;
  }
  return str.substr(trim_begin, trim_end + 1 - trim_begin);
}

Trim::TrimMode Trim::op_kind_to_trim_mode(const SqlStringOpKind op_kind) {
  switch (op_kind) {
    case SqlStringOpKind::TRIM:
      return Trim::TrimMode::BOTH;
    case SqlStringOpKind::LTRIM:
      return Trim::TrimMode::LEFT;
    case SqlStringOpKind::RTRIM:
      return Trim::TrimMode::RIGHT;
    default:
      UNREACHABLE();
      // Not reachable, but make compiler happy
      return Trim::TrimMode::BOTH;
  };
}

NullableStrType Substring::operator()(const std::string& str) const {
  // If start_ is negative then we start abs(start_) characters from the end
  // of the string
  const int64_t str_len = str.size();
  const int64_t wrapped_start = start_ >= 0 ? start_ : str_len + start_;
  const size_t capped_start =
      wrapped_start > str_len ? str_len : (wrapped_start < 0 ? 0 : wrapped_start);
  return str.substr(capped_start, length_);
}

std::optional<std::string_view> Substring::tryStringViewEval(
    const std::string_view str) const {
  // If start_ is negative then we start abs(start_) characters from the end
  // of the string
  const int64_t str_len = str.size();
  const int64_t wrapped_start = start_ >= 0 ? start_ : str_len + start_;
  const size_t capped_start =
      wrapped_start > str_len ? str_len : (wrapped_start < 0 ? 0 : wrapped_start);
  return str.substr(capped_start, length_);
}

NullableStrType Overlay::operator()(const std::string& base_str) const {
  // If start_ is negative then we start abs(start_) characters from the end
  // of the string
  const int64_t str_len = base_str.size();
  const int64_t wrapped_start = start_ >= 0 ? start_ : str_len + start_;
  const size_t capped_start =
      wrapped_start > str_len ? str_len : (wrapped_start < 0 ? 0 : wrapped_start);
  std::string replaced_str = base_str.substr(0, capped_start);
  replaced_str += insert_str_;
  const size_t remainder_start =
      std::min(wrapped_start + replacement_length_, size_t(str_len));
  const size_t remainder_length = static_cast<size_t>(str_len) - remainder_start;
  replaced_str += base_str.substr(remainder_start, remainder_length);
  return replaced_str;
}

NullableStrType Replace::operator()(const std::string& str) const {
  std::string replaced_str(str);

  size_t search_start_index = 0;
  while (true) {
    search_start_index = replaced_str.find(pattern_str_, search_start_index);
    if (search_start_index == std::string::npos) {
      break;
    }
    replaced_str.replace(search_start_index, pattern_str_len_, replacement_str_);
    search_start_index += replacement_str_len_;
  }
  return replaced_str;
}

NullableStrType SplitPart::operator()(const std::string& str) const {
  if (delimiter_.empty()) {
    return NullableStrType::present(str);
  }

  size_t target = split_part_;
  const bool from_end = reverse_ && delimiter_length_ == 1;
  if (reverse_ && !from_end) {
    // Overlapping delimiter matches need not partition the string the same way
    // from the right. Resolve this ordinal against the forward partition.
    size_t fields = 1;
    for (auto pos = str.find(delimiter_); pos != std::string::npos;
         pos = str.find(delimiter_, pos + delimiter_length_)) {
      ++fields;
    }
    if (target > fields) {
      return {};
    }
    target = fields - target + 1;
  }
  std::string_view remaining(str);
  for (size_t part = 1;; ++part) {
    const auto pos = from_end ? remaining.rfind(delimiter_) : remaining.find(delimiter_);
    if (part == target) {
      const auto field = from_end && pos != std::string_view::npos
                             ? remaining.substr(pos + delimiter_length_)
                             : remaining.substr(0, pos);
      return NullableStrType::present(std::string(field));
    }
    if (pos == std::string_view::npos) {
      return {};  // No subsequent field.
    }
    remaining =
        from_end ? remaining.substr(0, pos) : remaining.substr(pos + delimiter_length_);
  }
}

NullableStrType RegexpReplace::operator()(const std::string& str) const {
  const int64_t str_len = str.size();
  const int64_t pos = start_pos_ < 0 ? str_len + start_pos_ : start_pos_;
  const size_t wrapped_start = std::clamp(pos, int64_t(0), str_len);
  if (occurrence_ == 0L) {
    std::string result;
    std::string::const_iterator replace_start(str.cbegin() + wrapped_start);
    boost::regex_replace(std::back_inserter(result),
                         replace_start,
                         str.cend(),
                         regex_pattern_,
                         replacement_);
    return str.substr(0UL, wrapped_start) + result;
  } else {
    const auto occurrence_match_pos = RegexpReplace::get_nth_regex_match(
        str,
        wrapped_start,
        regex_pattern_,
        occurrence_ > 0 ? occurrence_ - 1 : occurrence_);
    if (occurrence_match_pos.first == std::string::npos) {
      // No match found, return original string
      return str;
    }
    std::string result;
    std::string::const_iterator replace_start(str.cbegin() + occurrence_match_pos.first);
    std::string::const_iterator replace_end(str.cbegin() + occurrence_match_pos.second);
    std::string replaced_match;
    boost::regex_replace(std::back_inserter(replaced_match),
                         replace_start,
                         replace_end,
                         regex_pattern_,
                         replacement_);
    return str.substr(0UL, occurrence_match_pos.first) + replaced_match +
           str.substr(occurrence_match_pos.second, std::string::npos);
  }
}

std::pair<size_t, size_t> RegexpReplace::get_nth_regex_match(
    const std::string& str,
    const size_t start_pos,
    const boost::regex& regex_pattern,
    const int64_t occurrence) {
  std::vector<std::pair<size_t, size_t>> regex_match_positions;
  std::string::const_iterator search_start(str.cbegin() + start_pos);
  boost::smatch match;
  int64_t match_idx = 0;
  size_t string_pos = start_pos;
  while (boost::regex_search(search_start, str.cend(), match, regex_pattern)) {
    string_pos += match.position(size_t(0)) + match.length(0);
    regex_match_positions.emplace_back(
        std::make_pair(string_pos - match.length(0), string_pos));
    if (match_idx++ == occurrence) {
      return regex_match_positions.back();
    }
    search_start =
        match.suffix().first;  // Move to position after last char of matched string
    // Position is relative to last match/initial iterator, so need to increment our
    // string_pos accordingly
  }
  // occurrence only could have a valid match if negative here,
  // but don't want to check in inner loop for performance reasons
  const int64_t wrapped_match = occurrence >= 0 ? occurrence : match_idx + occurrence;
  if (wrapped_match < 0 || wrapped_match >= match_idx) {
    // Represents a non-match
    return std::make_pair(std::string::npos, std::string::npos);
  }
  return regex_match_positions[wrapped_match];
}

NullableStrType RegexpSubstr::operator()(const std::string& str) const {
  const int64_t str_len = str.size();
  const int64_t pos = start_pos_ < 0 ? str_len + start_pos_ : start_pos_;
  const size_t wrapped_start = std::clamp(pos, int64_t(0), str_len);
  int64_t match_idx = 0;
  // Apears std::regex_search does not support string_view?
  std::vector<std::string> regex_matches;
  std::string::const_iterator search_start(str.cbegin() + wrapped_start);
  boost::smatch match;
  while (boost::regex_search(search_start, str.cend(), match, regex_pattern_)) {
    const bool selected = match_idx++ == occurrence_;
    if (selected || occurrence_ < 0) {
      auto value =
          sub_match_info_.first ? get_sub_match(match, sub_match_info_) : match.str();
      if (selected) {
        return value;
      }
      regex_matches.emplace_back(std::move(value));
    }
    search_start =
        match.suffix().first;  // Move to position after last char of matched string
  }
  const int64_t wrapped_match = occurrence_ >= 0 ? occurrence_ : match_idx + occurrence_;
  if (wrapped_match < 0 || wrapped_match >= match_idx) {
    return NullableStrType();
  }
  return regex_matches[wrapped_match];
}

std::string RegexpSubstr::get_sub_match(const boost::smatch& match,
                                        const std::pair<bool, int64_t> sub_match_info) {
  const int64_t num_sub_matches = match.size() - 1;
  const int64_t wrapped_sub_match = sub_match_info.second >= 0
                                        ? sub_match_info.second
                                        : num_sub_matches + sub_match_info.second;
  if (wrapped_sub_match < 0 || wrapped_sub_match >= num_sub_matches) {
    return "";
  }
  return match[wrapped_sub_match + 1];
}

std::pair<bool, int64_t> RegexpSubstr::set_sub_match_info(
    const std::string& regex_pattern,
    const int64_t sub_match_group_idx) {
  if (regex_pattern.find("e", 0UL) == std::string::npos) {
    return std::make_pair(false, 0UL);
  }
  return std::make_pair(
      true, sub_match_group_idx > 0L ? sub_match_group_idx - 1 : sub_match_group_idx);
}

NullableStrType RegexpCount::operator()(const std::string& str) const {
  UNREACHABLE() << "Invalid string output for RegexpCount";
  return {};
}

Datum RegexpCount::numericEval(const std::string_view str_view) const {
  if (str_view.empty()) {
    return NullDatum(return_ti_);
  }

  Datum return_datum;
  const int64_t str_len = str_view.size();
  const int64_t pos = start_pos_ < 0 ? str_len + start_pos_ : start_pos_;
  const size_t wrapped_start = std::clamp(pos, int64_t(0), str_len);
  auto search_start = str_view.data() + wrapped_start;
  auto search_end = str_view.data() + str_len;
  boost::cregex_iterator iter(search_start, search_end, regex_pattern_);
  boost::cregex_iterator end;

  int64_t num_matches = std::distance(iter, end);
  return_datum.bigintval = num_matches;

  return return_datum;
}

// json_path must start with "lax $", "strict $" or "$" (case-insensitive).
JsonValue::JsonParseMode JsonValue::parse_json_parse_mode(std::string_view json_path) {
  size_t const string_pos = json_path.find('$');
  if (string_pos == 0) {
    // Parsing mode was not explicitly specified, default to PARSE_MODE_LAX
    return JsonValue::JsonParseMode::PARSE_MODE_LAX;
  } else if (string_pos == std::string::npos) {
    throw std::runtime_error("JSON search path must include a '$' literal.");
  }
  std::string_view const prefix = json_path.substr(0, string_pos);
  if (boost::iequals(prefix, std::string_view("lax "))) {
    return JsonValue::JsonParseMode::PARSE_MODE_LAX;
  } else if (boost::iequals(prefix, std::string_view("strict "))) {
    if constexpr (JsonValue::allow_strict_json_parsing) {
      return JsonValue::JsonParseMode::PARSE_MODE_STRICT;
    } else {
      throw std::runtime_error("Strict parsing not currently supported for JSON_VALUE.");
    }
  } else {
    throw std::runtime_error("Issue parsing JSON_VALUE Parse Mode.");
  }
}

std::vector<JsonValue::JsonKey> JsonValue::parse_json_path(const std::string& json_path) {
  // Assume that parse_key_error_mode validated strict/lax mode
  size_t string_pos = json_path.find("$");
  if (string_pos == std::string::npos) {
    throw std::runtime_error("JSON search path must begin with '$' literal.");
  }
  string_pos += 1;  // Go to next character after $

  // Use tildas to enclose escaped regex string due to embedded ')"'
  static const auto& key_regex = *new boost::regex(
      R"~(^(\.(([[:alpha:]][[:alnum:]_-]*)|"([[:alpha:]][ [:alnum:]_-]*)"))|\[([[:digit:]]+)\])~",
      boost::regex_constants::extended | boost::regex_constants::optimize);
  static_assert(std::is_trivially_destructible_v<decltype(key_regex)>);

  std::string::const_iterator search_start(json_path.cbegin() + string_pos);
  boost::smatch match;
  std::vector<JsonKey> json_keys;
  while (boost::regex_search(search_start, json_path.cend(), match, key_regex)) {
    CHECK_EQ(match.size(), 6UL);
    if (match.position(size_t(0)) != 0L) {
      // Match wasn't found at beginning of string
      throw std::runtime_error("JSON search path parsing error: '" + json_path + "'");
    }
    size_t matching_expr = 0;
    if (match[3].matched) {
      // simple object key
      matching_expr = 3;
    } else if (match[4].matched) {
      // complex object key
      matching_expr = 4;
    } else if (match[5].matched) {
      // array key
      matching_expr = 5;
    }
    CHECK_GT(matching_expr, 0UL);
    string_pos += match.length(0);

    const std::string key_match(match[matching_expr].first, match[matching_expr].second);
    CHECK_GE(key_match.length(), 1UL);
    if (isalpha(key_match[0])) {
      // Object key
      json_keys.emplace_back(JsonKey(key_match));
    } else {
      // Array key
      json_keys.emplace_back(JsonKey(std::stoi(key_match)));
    }
    search_start =
        match.suffix().first;  // Move to position after last char of matched string
  }
  if (json_keys.empty()) {
    throw std::runtime_error("No keys found in JSON search path.");
  }
  if (string_pos < json_path.size()) {
    throw std::runtime_error("JSON path parsing error.");
  }
  return json_keys;
}

NullableStrType JsonValue::operator()(const std::string& str) const {
  rapidjson::Document document;
  if (document.Parse(str.c_str()).HasParseError()) {
    if constexpr (JsonValue::allow_strict_json_parsing) {
      return handle_parse_error(str);
    } else {
      return NullableStrType();
    }
  }
  rapidjson::Value& json_val = document;
  for (const auto& json_key : json_keys_) {
    switch (json_key.key_kind) {
      case JsonKeyKind::JSON_OBJECT: {
        if (!json_val.IsObject() || !json_val.HasMember(json_key.object_key)) {
          if constexpr (JsonValue::allow_strict_json_parsing) {
            return handle_key_error(str);
          } else {
            return NullableStrType();
          }
        }
        json_val = json_val[json_key.object_key];
        break;
      }
      case JsonKeyKind::JSON_ARRAY: {
        if (!json_val.IsArray() || json_val.Size() <= json_key.array_key) {
          if constexpr (JsonValue::allow_strict_json_parsing) {
            return handle_key_error(str);
          } else {
            return NullableStrType();
          }
        }
        json_val = json_val[json_key.array_key];
        break;
      }
    }
  }
  // Now get value as string
  if (json_val.IsString()) {
    return NullableStrType::present(
        std::string(json_val.GetString(), json_val.GetStringLength()));
  } else if (json_val.IsNumber()) {
    if (json_val.IsDouble()) {
      return NullableStrType(std::to_string(json_val.GetDouble()));
    } else if (json_val.IsInt64()) {
      return NullableStrType(std::to_string(json_val.GetInt64()));
    } else if (json_val.IsUint64()) {
      // Need to cover range of uint64 that can't fit int in64
      return NullableStrType(std::to_string(json_val.GetUint64()));
    } else {
      // A bit defensive, as I'm fairly sure json does not
      // support numeric types with widths > 64 bits, so may drop
      if constexpr (JsonValue::allow_strict_json_parsing) {
        return handle_key_error(str);
      } else {
        return NullableStrType();
      }
    }
  } else if (json_val.IsBool()) {
    return NullableStrType(std::string(json_val.IsTrue() ? "true" : "false"));
  } else if (json_val.IsNull()) {
    return NullableStrType();
  } else {
    // For any unhandled type - we may move this to a CHECK after gaining
    // more confidence in prod
    if constexpr (JsonValue::allow_strict_json_parsing) {
      return handle_key_error(str);
    } else {
      return NullableStrType();
    }
  }
}

NullableStrType Base64Encode::operator()(const std::string& str) const {
  return shared::encode_base64(str);
}

NullableStrType Base64Decode::operator()(const std::string& str) const {
  return shared::decode_base64(str);
}

namespace {
// Unreserved characters https://www.rfc-editor.org/rfc/rfc3986#section-2.3
bool is_normal(char const c) {
  return std::isalnum(c) || c == '-' || c == '.' || c == '_' || c == '~';
}

// True iff c will be encoded into a single character.
bool is_singular(char const c) {
  return is_normal(c) || c == ' ';
}

// Count % chars that are eligible to begin a url-encoded triplet.
size_t count_percents(std::string const& str) {
  size_t n_percents = 0u;
  if (2u < str.size()) {
    for (size_t i = 0u; i < str.size() - 2u; ++i) {
      if (str[i] == '%') {
        ++n_percents;
        i += 2u;
      }
    }
  }
  return n_percents;
}

// If hex is a hex digit, return int value from 0-15. Otherwise undefined.
int nibble(char const hex) {
  return 'A' <= hex ? std::toupper(hex) + (10 - 'A') : hex - '0';
}
}  // namespace

// Encode unreserved characters (RFC 3986 Sec. 2.3) into themselves.
// Encode space ' ' into plus '+'.
// Encode all other characters c into "%XX" where XX is the hex value of c.
NullableStrType UrlEncode::operator()(const std::string& str) const {
  constexpr char const* tr = "0123456789ABCDEF";
  // Number of characters in string that will be copied/translated into a single char.
  size_t const n_singular = std::count_if(str.begin(), str.end(), is_singular);
  std::string encoded;
  encoded.reserve(str.size() + 2u * (str.size() - n_singular));
  for (char const c : str) {
    if (is_normal(c)) {
      encoded.append(1u, c);
    } else if (c == ' ') {
      encoded.append(1u, '+');
    } else {
      encoded.append(1u, '%');
      encoded.append(1u, tr[(c >> 4) & 0xf]);
      encoded.append(1u, tr[c & 0xf]);
    }
  }
  return encoded;
}

// Inverse of UrlEncode::operator(). Garbage in, garbage out, but must never segfault.
NullableStrType UrlDecode::operator()(const std::string& str) const {
  size_t const n_percents = count_percents(str);
  std::string decoded;
  decoded.reserve(str.size() - 2u * n_percents);
  for (size_t i = 0u; i < str.size(); ++i) {
    if (str[i] == '%' && i + 2u < str.size()) {
      decoded.append(1u, nibble(str[i + 1u]) << 4 ^ nibble(str[i + 2u]));
      i += 2u;  // Skip the two hexadecimal digits
    } else if (str[i] == '+') {
      decoded.append(1u, ' ');
    } else {  // Append normal characters, or % if one of last two characters.
      decoded.append(1u, str[i]);
    }
  }
  return decoded;
}

namespace {
const char* translateCPRLibraryErrorCode(int32_t error_code) {
  switch (error_code) {
    case CURLE_OK:
      return "OK";
    case CURLE_UNSUPPORTED_PROTOCOL:
      return "UNSUPPORTED_PROTOCOL";
    case CURLE_URL_MALFORMAT:
      return "INVALID_URL_FORMAT";
    case CURLE_COULDNT_RESOLVE_PROXY:
      return "PROXY_RESOLUTION_FAILURE";
    case CURLE_COULDNT_RESOLVE_HOST:
      return "HOST_RESOLUTION_FAILURE";
    case CURLE_COULDNT_CONNECT:
      return "CONNECTION_FAILURE";
    case CURLE_OPERATION_TIMEDOUT:
      return "OPERATION_TIMEDOUT";
    case CURLE_SSL_CONNECT_ERROR:
      return "SSL_CONNECT_ERROR";
#if LIBCURL_VERSION_NUM < 0x073e00
    case CURLE_PEER_FAILED_VERIFICATION:
      return "SSL_REMOTE_CERTIFICATE_ERROR";
#endif
    case CURLE_ABORTED_BY_CALLBACK:
    case CURLE_WRITE_ERROR:
      return "REQUEST_CANCELLED";
    case CURLE_GOT_NOTHING:
      return "EMPTY_RESPONSE";
    case CURLE_SSL_ENGINE_NOTFOUND:
    case CURLE_SSL_ENGINE_SETFAILED:
      return "GENERIC_SSL_ERROR";
    case CURLE_SEND_ERROR:
      return "NETWORK_SEND_FAILURE";
    case CURLE_RECV_ERROR:
      return "NETWORK_RECEIVE_ERROR";
    case CURLE_SSL_CERTPROBLEM:
      return "SSL_LOCAL_CERTIFICATE_ERROR";
    case CURLE_SSL_CIPHER:
      return "GENERIC_SSL_ERROR";
#if LIBCURL_VERSION_NUM >= 0x073e00
    case CURLE_PEER_FAILED_VERIFICATION:
      return "SSL_REMOTE_CERTIFICATE_ERROR";
#else
    case CURLE_SSL_CACERT:
      return "SSL_CACERT_ERROR";
#endif
    case CURLE_USE_SSL_FAILED:
    case CURLE_SSL_ENGINE_INITFAILED:
      return "GENERIC_SSL_ERROR";
    case CURLE_SSL_CACERT_BADFILE:
      return "SSL_CACERT_ERROR";
    case CURLE_SSL_SHUTDOWN_FAILED:
      return "GENERIC_SSL_ERROR";
    case CURLE_SSL_CRL_BADFILE:
    case CURLE_SSL_ISSUER_ERROR:
      return "SSL_CACERT_ERROR";
    case CURLE_TOO_MANY_REDIRECTS:
      return "TOO_MANY_REDIRECTS";
    default:
      return "INTERNAL_ERROR";
  }
}
}  // namespace

NullableStrType LLMTransform::operator()(const std::string& str_val) const {
  {
    std::shared_lock<std::shared_mutex> read_lock(translation_cache_lock_);
    auto it = translation_cache_.find(str_val);
    if (it != translation_cache_.end()) {
      return it->second;
    }
  }

  rapidjson::Document input_json;
  input_json.SetObject();
  std::ostringstream oss;
  oss << prompt_ << ":\n" << str_val;
  rapidjson::Document::AllocatorType& allocator = input_json.GetAllocator();
  input_json.AddMember(
      "question", rapidjson::Value(oss.str().c_str(), allocator).Move(), allocator);
  input_json.AddMember("temperature", rapidjson::Value(0).Move(), allocator);
  input_json.AddMember("max_tokens", rapidjson::Value(256).Move(), allocator);
  input_json.AddMember(
      "llm_type", rapidjson::Value("default", allocator).Move(), allocator);

  // Add the constraint_values_ array to the JSON object
  if (!constraint_values_.empty()) {
    rapidjson::Value guided_choice(rapidjson::kArrayType);
    for (const auto& constraint : constraint_values_) {
      guided_choice.PushBack(rapidjson::Value().SetString(constraint.c_str(), allocator),
                             allocator);
    }
    input_json.AddMember("guided_choice", guided_choice, allocator);
  } else if (!constraint_regex_.empty()) {
    input_json.AddMember("guided_regex",
                         rapidjson::Value(constraint_regex_.c_str(), allocator).Move(),
                         allocator);
  }

  rapidjson::StringBuffer buffer;
  rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
  input_json.Accept(writer);

  auto const query = std::string(buffer.GetString(), buffer.GetSize());

  std::stringstream cpr_url_oss;
  cpr_url_oss << g_heavyiq_url.c_str() << "/llm/call-llm";
  std::string cpr_url = cpr_url_oss.str();
  cpr::Header header{{"accept", "application/json"},
                     {"Content-Type", "application/json"}};

  // Make the POST request to the URL
  // cpr may throw while building the Response for a failed request (e.g. a null
  // effective URL from curl), before any status code is available to check
  cpr::Response r;
  try {
    r = cpr::Post(cpr::Url{cpr_url},
                  cpr::Body{query},
                  header,
                  cpr::Timeout{g_llm_transform_call_timeout_ms});
  } catch (std::exception const& e) {
    throw std::runtime_error(std::string("LLM_TRANSFORM failed: ") + e.what());
  }

  // Process the response
  rapidjson::Document response;
  response.Parse(r.text.c_str());

  // Check status of the operation and the parse result
  if (r.status_code != 200 || response.HasParseError() ||
      !response.HasMember("response")) {
    std::ostringstream oss2;
    oss2 << "LLM_TRANSFORM failed: ";
    if (r.status_code != 200) {
      oss2 << "Status Code: " << r.status_code << " (";
      oss2 << translateCPRLibraryErrorCode(r.status_code);
      oss2 << ")";
    } else if (response.HasParseError()) {
      oss2 << rapidjson::GetParseError_En(response.GetParseError());
    } else {
      oss2 << "No \'response\' field in the returned JSON";
    }
    throw std::runtime_error(oss2.str());
  } else {
    auto output = response["response"].GetString();
    {
      std::lock_guard<std::shared_mutex> write_lock(translation_cache_lock_);
      translation_cache_.emplace(str_val, output);
    }
    return NullableStrType{std::string(output)};
  }
}

std::string StringOps::operator()(const std::string& str) const {
  return evalNullable(str).str;
}

namespace {
bool distinguishes_empty_string(const StringOpInfo& op) {
  const auto kind = op.getOpKind();
  return kind == SqlStringOpKind::JSON_VALUE || kind == SqlStringOpKind::SPLIT_PART ||
         isNullableCaseTransform(kind, op.getReturnType());
}
}  // namespace

bool StringOps::canReturnEmptyString() const {
  return !string_ops_.empty() &&
         distinguishes_empty_string(string_ops_.back()->getOpInfo());
}

bool needsPresentEmptyInput(const std::vector<StringOpInfo>& infos) {
  return std::any_of(infos.begin(), infos.end(), distinguishes_empty_string);
}

NullableStrType StringOps::evalNullable(std::string_view str) const {
  NullableStrType modified_str(str);
  if (needs_present_empty_input_ && str.empty()) {
    // An actual dictionary entry is a present input, even when its length is zero.
    modified_str.is_null = false;
  }
  for (const auto& string_op : string_ops_) {
    if (modified_str.is_null) {
      break;
    }
    modified_str = string_op->operator()(modified_str.str);
  }
  return modified_str;
}

std::string StringOps::multi_input_eval(const std::string_view str1,
                                        const std::string_view str2) const {
  NullableStrType modified_str1(str1);
  NullableStrType modified_str2(str2);
  if (modified_str1.is_null || modified_str2.is_null) {
    return "";  // How we currently represent dictionary-encoded nulls
  }
  for (const auto& string_op : string_ops_) {
    modified_str1 = string_op->operator()(modified_str1.str, modified_str2.str);
    if (modified_str1.is_null) {
      return "";  // How we currently represent dictionary-encoded nulls
    }
  }
  return modified_str1.str;
}

std::optional<std::string_view> StringOps::evalViewOrCopy(const std::string_view sv,
                                                          std::string& sv_storage) const {
  if (string_ops_.size() == 1) {
    if (const auto view_result = string_ops_.front()->tryStringViewEval(sv)) {
      return view_result->empty() ? std::nullopt : view_result;
    }
  }
  return operator()(sv, sv_storage);
}

std::optional<std::string_view> StringOps::operator()(std::string_view sv,
                                                      std::string& sv_storage) const {
  auto result = evalNullable(sv);
  if (result.is_null) {
    return std::nullopt;
  }
  sv_storage = std::move(result.str);
  return sv_storage;
}

Datum StringOps::numericEval(const std::string_view str) const {
  const auto num_string_producing_ops = string_ops_.size() - 1;
  if (num_string_producing_ops == 0UL) {
    // Short circuit and avoid transformation to string if
    // only have one string->numeric op
    return string_ops_.back()->numericEval(str);
  }
  NullableStrType modified_str(str);
  for (size_t string_op_idx = 0; string_op_idx < num_string_producing_ops;
       ++string_op_idx) {
    const auto& string_op = string_ops_[string_op_idx];
    modified_str = string_op->operator()(modified_str.str);
    if (modified_str.is_null) {
      break;
    }
  }
  return string_ops_.back()->numericEval(modified_str.str);
}

Datum StringOps::numericEval(const std::string_view str1,
                             const std::string_view str2) const {
  const auto num_string_producing_ops = string_ops_.size() - 1;
  // All string ops should be evaluated before invoking
  // numericEval with two non-literal string inputs, so
  // num string producing ops should be 0 here
  CHECK_EQ(num_string_producing_ops, 0UL);
  return string_ops_.back()->numericEval(str1, str2);
}

std::vector<std::unique_ptr<const StringOp>> StringOps::genStringOpsFromOpInfos(
    const std::vector<StringOpInfo>& string_op_infos) const {
  // Should we handle pure literal expressions here as well
  // even though they are currently rewritten to string literals?
  std::vector<std::unique_ptr<const StringOp>> string_ops;
  string_ops.reserve(string_op_infos.size());
  for (const auto& string_op_info : string_op_infos) {
    string_ops.emplace_back(gen_string_op(string_op_info));
  }
  return string_ops;
}

const std::vector<std::unique_ptr<const StringOp>>& StringOps::getStringOps() const {
  return string_ops_;
}

const SQLTypeInfo& StringOps::getLastStringOpsReturnType() const {
  return string_ops_.back()->getOpInfo().getReturnType();
}

// Free functions follow

std::unique_ptr<const StringOp> gen_string_op(const StringOpInfo& string_op_info) {
  std::optional<std::string> var_string_optional_literal;
  const auto op_kind = string_op_info.getOpKind();
  const auto& return_ti = string_op_info.getReturnType();

  if (string_op_info.hasNullLiteralArg()) {
    return std::make_unique<const NullOp>(
        return_ti, var_string_optional_literal, op_kind, string_op_info);
  }

  const auto num_non_variable_literals = string_op_info.numNonVariableLiterals();
  if (string_op_info.hasVarStringLiteral()) {
    CHECK_EQ(num_non_variable_literals + 1UL, string_op_info.numLiterals());
    var_string_optional_literal = string_op_info.getStringLiteral(0);
  }

  switch (op_kind) {
    case SqlStringOpKind::LOWER: {
      CHECK_EQ(num_non_variable_literals, 0UL);
      return std::make_unique<const Lower>(var_string_optional_literal, string_op_info);
    }
    case SqlStringOpKind::UPPER: {
      CHECK_EQ(num_non_variable_literals, 0UL);
      return std::make_unique<const Upper>(var_string_optional_literal, string_op_info);
    }
    case SqlStringOpKind::INITCAP: {
      CHECK_EQ(num_non_variable_literals, 0UL);
      return std::make_unique<const InitCap>(var_string_optional_literal, string_op_info);
    }
    case SqlStringOpKind::REVERSE: {
      CHECK_EQ(num_non_variable_literals, 0UL);
      return std::make_unique<const Reverse>(var_string_optional_literal, string_op_info);
    }
    case SqlStringOpKind::REPEAT: {
      CHECK_EQ(num_non_variable_literals, 1UL);
      const auto num_repeats_literal = string_op_info.getIntLiteral(1);
      return std::make_unique<const Repeat>(
          var_string_optional_literal, num_repeats_literal, string_op_info);
    }
    case SqlStringOpKind::CONCAT:
    case SqlStringOpKind::RCONCAT: {
      CHECK_GE(num_non_variable_literals, 0UL);
      CHECK_LE(num_non_variable_literals, 1UL);
      if (num_non_variable_literals == 1UL) {
        const auto str_literal = string_op_info.getStringLiteral(1);
        // Handle lhs literals by having RCONCAT operator set a flag
        return std::make_unique<const Concat>(var_string_optional_literal,
                                              str_literal,
                                              op_kind == SqlStringOpKind::RCONCAT,
                                              string_op_info);
      } else {
        return std::make_unique<const Concat>(var_string_optional_literal,
                                              string_op_info);
      }
    }
    case SqlStringOpKind::LPAD:
    case SqlStringOpKind::RPAD: {
      CHECK_EQ(num_non_variable_literals, 2UL);
      const auto padded_length_literal = string_op_info.getIntLiteral(1);
      const auto padding_string_literal = string_op_info.getStringLiteral(2);
      return std::make_unique<Pad>(var_string_optional_literal,
                                   op_kind,
                                   padded_length_literal,
                                   padding_string_literal,
                                   string_op_info);
    }
    case SqlStringOpKind::TRIM:
    case SqlStringOpKind::LTRIM:
    case SqlStringOpKind::RTRIM: {
      CHECK_EQ(num_non_variable_literals, 1UL);
      const auto trim_chars_literal = string_op_info.getStringLiteral(1);
      return std::make_unique<Trim>(
          var_string_optional_literal, op_kind, trim_chars_literal, string_op_info);
    }
    case SqlStringOpKind::SUBSTRING: {
      CHECK_GE(num_non_variable_literals, 1UL);
      CHECK_LE(num_non_variable_literals, 2UL);
      const auto start_pos_literal = string_op_info.getIntLiteral(1);
      const bool has_length_literal = string_op_info.intLiteralArgAtIdxExists(2);
      if (has_length_literal) {
        const auto length_literal = string_op_info.getIntLiteral(2);
        return std::make_unique<const Substring>(var_string_optional_literal,
                                                 start_pos_literal,
                                                 length_literal,
                                                 string_op_info);
      } else {
        return std::make_unique<const Substring>(
            var_string_optional_literal, start_pos_literal, string_op_info);
      }
    }
    case SqlStringOpKind::OVERLAY: {
      CHECK_GE(num_non_variable_literals, 2UL);
      CHECK_LE(num_non_variable_literals, 3UL);
      const auto replace_string_literal = string_op_info.getStringLiteral(1);
      const auto start_pos_literal = string_op_info.getIntLiteral(2);
      const bool has_length_literal = string_op_info.intLiteralArgAtIdxExists(3);
      if (has_length_literal) {
        const auto length_literal = string_op_info.getIntLiteral(3);
        return std::make_unique<const Overlay>(var_string_optional_literal,
                                               replace_string_literal,
                                               start_pos_literal,
                                               length_literal,
                                               string_op_info);
      } else {
        return std::make_unique<const Overlay>(var_string_optional_literal,
                                               replace_string_literal,
                                               start_pos_literal,
                                               string_op_info);
      }
    }
    case SqlStringOpKind::REPLACE: {
      CHECK_GE(num_non_variable_literals, 2UL);
      CHECK_LE(num_non_variable_literals, 2UL);
      const auto pattern_string_literal = string_op_info.getStringLiteral(1);
      const auto replacement_string_literal = string_op_info.getStringLiteral(2);
      return std::make_unique<const Replace>(var_string_optional_literal,
                                             pattern_string_literal,
                                             replacement_string_literal,
                                             string_op_info);
    }
    case SqlStringOpKind::SPLIT_PART: {
      CHECK_GE(num_non_variable_literals, 2UL);
      CHECK_LE(num_non_variable_literals, 2UL);
      const auto delimiter_literal = string_op_info.getStringLiteral(1);
      const auto split_part_literal = string_op_info.getIntLiteral(2);
      return std::make_unique<const SplitPart>(var_string_optional_literal,
                                               delimiter_literal,
                                               split_part_literal,
                                               string_op_info);
    }
    case SqlStringOpKind::REGEXP_REPLACE: {
      CHECK_GE(num_non_variable_literals, 5UL);
      CHECK_LE(num_non_variable_literals, 5UL);
      const auto pattern_literal = string_op_info.getStringLiteral(1);
      const auto replacement_literal = string_op_info.getStringLiteral(2);
      const auto start_pos_literal = string_op_info.getIntLiteral(3);
      const auto occurrence_literal = string_op_info.getIntLiteral(4);
      const auto regex_params_literal = string_op_info.getStringLiteral(5);
      return std::make_unique<const RegexpReplace>(var_string_optional_literal,
                                                   pattern_literal,
                                                   replacement_literal,
                                                   start_pos_literal,
                                                   occurrence_literal,
                                                   regex_params_literal,
                                                   string_op_info);
    }
    case SqlStringOpKind::REGEXP_SUBSTR: {
      CHECK_GE(num_non_variable_literals, 5UL);
      CHECK_LE(num_non_variable_literals, 5UL);
      const auto pattern_literal = string_op_info.getStringLiteral(1);
      const auto start_pos_literal = string_op_info.getIntLiteral(2);
      const auto occurrence_literal = string_op_info.getIntLiteral(3);
      const auto regex_params_literal = string_op_info.getStringLiteral(4);
      const auto sub_match_idx_literal = string_op_info.getIntLiteral(5);
      return std::make_unique<const RegexpSubstr>(var_string_optional_literal,
                                                  pattern_literal,
                                                  start_pos_literal,
                                                  occurrence_literal,
                                                  regex_params_literal,
                                                  sub_match_idx_literal,
                                                  string_op_info);
    }
    case SqlStringOpKind::REGEXP_COUNT: {
      CHECK_GE(num_non_variable_literals, 3UL);
      CHECK_LE(num_non_variable_literals, 3UL);
      const auto pattern_literal = string_op_info.getStringLiteral(1);
      const auto start_pos_literal = string_op_info.getIntLiteral(2);
      const auto regex_params_literal = string_op_info.getStringLiteral(3);
      return std::make_unique<const RegexpCount>(var_string_optional_literal,
                                                 pattern_literal,
                                                 start_pos_literal,
                                                 regex_params_literal,
                                                 string_op_info);
    }
    case SqlStringOpKind::JSON_VALUE: {
      CHECK_EQ(num_non_variable_literals, 1UL);
      const auto json_path_literal = string_op_info.getStringLiteral(1);
      return std::make_unique<const JsonValue>(
          var_string_optional_literal, json_path_literal, string_op_info);
    }
    case SqlStringOpKind::BASE64_ENCODE: {
      CHECK_EQ(num_non_variable_literals, 0UL);
      return std::make_unique<const Base64Encode>(var_string_optional_literal,
                                                  string_op_info);
    }
    case SqlStringOpKind::BASE64_DECODE: {
      CHECK_EQ(num_non_variable_literals, 0UL);
      return std::make_unique<const Base64Decode>(var_string_optional_literal,
                                                  string_op_info);
    }
    case SqlStringOpKind::URL_ENCODE: {
      CHECK_EQ(num_non_variable_literals, 0UL);
      return std::make_unique<const UrlEncode>(var_string_optional_literal,
                                               string_op_info);
    }
    case SqlStringOpKind::URL_DECODE: {
      CHECK_EQ(num_non_variable_literals, 0UL);
      return std::make_unique<const UrlDecode>(var_string_optional_literal,
                                               string_op_info);
    }
    case SqlStringOpKind::LLM_TRANSFORM: {
      CHECK_GE(num_non_variable_literals, 1UL);
      CHECK_LE(num_non_variable_literals, 2UL);
      CHECK(string_op_info.stringLiteralArgAtIdxExists(1));
      const auto prompt_literal = string_op_info.getStringLiteral(1);
      const bool has_constraint_literal = string_op_info.stringLiteralArgAtIdxExists(2);
      if (has_constraint_literal) {
        const auto constraint_literal = string_op_info.getStringLiteral(2);
        return std::make_unique<const LLMTransform>(var_string_optional_literal,
                                                    prompt_literal,
                                                    constraint_literal,
                                                    string_op_info);
      }
      return std::make_unique<const LLMTransform>(
          var_string_optional_literal, prompt_literal, string_op_info);
    }
    case SqlStringOpKind::TRY_STRING_CAST: {
      CHECK_EQ(num_non_variable_literals, 0UL);
      return std::make_unique<const TryStringCast>(
          return_ti, var_string_optional_literal, string_op_info);
    }
    case SqlStringOpKind::POSITION: {
      CHECK_GE(num_non_variable_literals, 1UL);
      CHECK_LE(num_non_variable_literals, 2UL);
      const auto search_literal = string_op_info.getStringLiteral(1);
      const bool has_start_pos_literal = string_op_info.intLiteralArgAtIdxExists(2);
      if (has_start_pos_literal) {
        const auto start_pos_literal = string_op_info.getIntLiteral(2);
        return std::make_unique<const Position>(var_string_optional_literal,
                                                search_literal,
                                                start_pos_literal,
                                                string_op_info);
      } else {
        return std::make_unique<const Position>(
            var_string_optional_literal, search_literal, string_op_info);
      }
    }
    case SqlStringOpKind::JAROWINKLER_SIMILARITY: {
      CHECK_GE(num_non_variable_literals, 0UL);
      CHECK_LE(num_non_variable_literals, 1UL);
      if (num_non_variable_literals == 1UL) {
        const auto str_literal = string_op_info.getStringLiteral(1);
        return std::make_unique<const JarowinklerSimilarity>(
            var_string_optional_literal, str_literal, string_op_info);
      } else {
        return std::make_unique<const JarowinklerSimilarity>(var_string_optional_literal,
                                                             string_op_info);
      }
    }
    case SqlStringOpKind::LEVENSHTEIN_DISTANCE: {
      CHECK_GE(num_non_variable_literals, 0UL);
      CHECK_LE(num_non_variable_literals, 1UL);
      if (num_non_variable_literals == 1UL) {
        const auto str_literal = string_op_info.getStringLiteral(1);
        return std::make_unique<const LevenshteinDistance>(
            var_string_optional_literal, str_literal, string_op_info);
      } else {
        return std::make_unique<const LevenshteinDistance>(var_string_optional_literal,
                                                           string_op_info);
      }
    }
    case SqlStringOpKind::HASH: {
      CHECK_GE(num_non_variable_literals, 0UL);
      CHECK_LE(num_non_variable_literals, 1UL);
      const bool has_seed_literal = string_op_info.intLiteralArgAtIdxExists(1);
      if (has_seed_literal) {
        const auto seed_literal = string_op_info.getIntLiteral(1);
        return std::make_unique<const Hash>(
            var_string_optional_literal, seed_literal, string_op_info);
      } else {
        return std::make_unique<const Hash>(var_string_optional_literal, string_op_info);
      }
    }
    default:
      UNREACHABLE();
      return {};
  }
}

std::pair<std::string, bool /* is null */> apply_string_op_to_literals(
    const StringOpInfo& string_op_info) {
  CHECK(string_op_info.hasVarStringLiteral());
  if (string_op_info.hasNullLiteralArg()) {
    const std::string null_str{""};
    return std::make_pair(null_str, true);
  }
  const auto string_op = gen_string_op(string_op_info);
  if (isNullableCaseTransform(string_op_info.getOpKind(),
                              string_op_info.getReturnType())) {
    // SQL NULL was handled above. A zero-length input literal here is present.
    return (*string_op)(string_op->getVarStringLiteral()).toPair();
  }
  return string_op->operator()().toPair();
}

Datum apply_numeric_op_to_literals(const StringOpInfo& string_op_info) {
  CHECK(string_op_info.hasVarStringLiteral());
  const auto string_op = gen_string_op(string_op_info);
  return string_op->numericEval();
}

}  // namespace StringOps_Namespace
