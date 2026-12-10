/*
 * SPDX-FileCopyrightText: Copyright (c) 2014-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file        FileMgr.h
 * @brief
 *
 */

#include "DataMgr/FileMgr/FileMgr.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <future>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <boost/algorithm/string/predicate.hpp>
#include <boost/filesystem.hpp>
#include <boost/lexical_cast.hpp>
#include <boost/system/error_code.hpp>

#include "DataMgr/FileMgr/GlobalFileMgr.h"
#include "Shared/File.h"
#include "Shared/checked_alloc.h"
#include "Shared/heavyai_fs.h"
#include "Shared/measure.h"
#include "Shared/scope.h"

using namespace std;

extern bool g_read_only;
extern bool g_multi_instance;

namespace File_Namespace {

bool g_enable_file_mgr_manifests{false};

const char* table_metadata_policy_name(TableMetadataPolicy policy) {
  switch (policy) {
    case TableMetadataPolicy::Pages:
      return "PAGES";
    case TableMetadataPolicy::SidecarCache:
      return "SIDECAR_CACHE";
    case TableMetadataPolicy::SidecarOnly:
      return "SIDECAR_ONLY";
  }
  throw std::invalid_argument("Unknown table metadata policy");
}

TableMetadataPolicy parse_table_metadata_policy(const std::string& name) {
  for (auto policy : {TableMetadataPolicy::Pages,
                      TableMetadataPolicy::SidecarCache,
                      TableMetadataPolicy::SidecarOnly}) {
    if (boost::iequals(name, table_metadata_policy_name(policy))) {
      return policy;
    }
  }
  throw std::invalid_argument("Invalid STORAGE_METADATA '" + name +
                              "': expected PAGES, SIDECAR_CACHE or SIDECAR_ONLY.");
}

FileMgr::FileMgr(const int32_t device_id,
                 GlobalFileMgr* gfm,
                 const TablePair file_mgr_key,
                 const int32_t max_rollback_epochs,
                 const size_t num_reader_threads,
                 const int32_t epoch,
                 const TableMetadataPolicy metadata_policy)
    : AbstractBufferMgr(device_id)
    , maxRollbackEpochs_(max_rollback_epochs)
    , nextFileId_(0)
    , gfm_(gfm)
    , fileMgrKey_(file_mgr_key)
    , table_metadata_policy_(metadata_policy)
    , page_size_(gfm->getPageSize())
    , metadata_page_size_(gfm->getMetadataPageSize()) {
  init(num_reader_threads, epoch);
}

// used only to initialize enough to drop
FileMgr::FileMgr(const int32_t device_id,
                 GlobalFileMgr* gfm,
                 const TablePair file_mgr_key,
                 const bool run_core_init)
    : AbstractBufferMgr(device_id)
    , maxRollbackEpochs_(-1)
    , nextFileId_(0)
    , gfm_(gfm)
    , fileMgrKey_(file_mgr_key)
    , page_size_(gfm->getPageSize())
    , metadata_page_size_(gfm->getMetadataPageSize()) {
  fileMgrBasePath_ = tableDirectory(*gfm_, fileMgrKey_);
  epochFile_ = nullptr;
  files_.clear();
  if (run_core_init) {
    coreInit();
  }
}

FileMgr::FileMgr(GlobalFileMgr* gfm, std::string base_path)
    : AbstractBufferMgr(0)
    , maxRollbackEpochs_(-1)
    , fileMgrBasePath_(base_path)
    , nextFileId_(0)
    , gfm_(gfm)
    , fileMgrKey_(0, 0)
    , page_size_(gfm->getPageSize())
    , metadata_page_size_(gfm->getMetadataPageSize()) {
  init(base_path, -1);
}

// For testing purposes only
FileMgr::FileMgr(const int epoch)
    : AbstractBufferMgr(-1)
    , page_size_(DEFAULT_PAGE_SIZE)
    , metadata_page_size_(DEFAULT_METADATA_PAGE_SIZE) {
  epoch_.ceiling(epoch);
}

// Used to initialize CachingFileMgr.
FileMgr::FileMgr(const size_t page_size, const size_t metadata_page_size)
    : AbstractBufferMgr(0)
    , page_size_(page_size)
    , metadata_page_size_(metadata_page_size) {}

FileMgr::~FileMgr() {
  // Buffers still pinned by an external owner are detached instead of freed so
  // their last unPin reclaims them. Unpinned buffers are deleted here.
  for (auto chunk_it = chunkIndex_.begin(); chunk_it != chunkIndex_.end();) {
    auto* buffer = chunk_it->second;
    if (!buffer->detachForDelete(files_, num_reader_threads_, epoch(), false)) {
      delete buffer;
    }
    chunk_it = chunkIndex_.erase(chunk_it);
  }

  files_.clear();

  if (epochFile_) {
    close(epochFile_);
    epochFile_ = nullptr;
  }

  if (DBMetaFile_) {
    close(DBMetaFile_);
    DBMetaFile_ = nullptr;
  }
}

std::string FileMgr::tableDirectory(const GlobalFileMgr& gfm, const TablePair& key) {
  return gfm.getBasePath() + "table_" + std::to_string(key.first) + "_" +
         std::to_string(key.second);
}

bool FileMgr::coreInit() {
  heavyai::unique_lock<heavyai::shared_mutex> write_lock(files_rw_mutex_);
  fileMgrBasePath_ = tableDirectory(*gfm_, fileMgrKey_);
  boost::filesystem::path path(fileMgrBasePath_);
  if (boost::filesystem::exists(path)) {
    if (!boost::filesystem::is_directory(path)) {
      LOG(FATAL) << "Specified path '" << fileMgrBasePath_
                 << "' for table data is not a directory.";
    }
    migrateToLatestFileMgrVersion();
    openAndReadEpochFile(EPOCH_FILENAME);
    return true;
  }
  return false;
}

FileMetadata FileMgr::getMetadataForFile(
    const boost::filesystem::directory_iterator& fileIterator) const {
  FileMetadata fileMetadata;
  fileMetadata.is_data_file = false;
  fileMetadata.file_path = fileIterator->path().string();
  if (!boost::filesystem::is_regular_file(fileIterator->status())) {
    return fileMetadata;
  }
  // note that boost::filesystem leaves preceding dot on
  // extension - hence DATA_FILE_EXT is ".data"
  std::string extension(fileIterator->path().extension().string());
  if (extension == DATA_FILE_EXT) {
    std::string fileStem(fileIterator->path().stem().string());
    // remove trailing dot if any
    if (fileStem.size() > 0 && fileStem.back() == '.') {
      fileStem = fileStem.substr(0, fileStem.size() - 1);
    }
    size_t dotPos = fileStem.find_last_of(".");  // should only be one
    if (dotPos == std::string::npos) {
      LOG(FATAL) << "File `" << fileIterator->path()
                 << "` does not carry page size information in the filename.";
    }
    fileMetadata.is_data_file = true;
    fileMetadata.file_id = boost::lexical_cast<int>(fileStem.substr(0, dotPos));
    fileMetadata.page_size =
        boost::lexical_cast<size_t>(fileStem.substr(dotPos + 1, fileStem.size()));
    if (fileMetadata.page_size == 0) {
      throw std::runtime_error("Native data file has a zero page size: " +
                               fileMetadata.file_path);
    }

    fileMetadata.file_size = boost::filesystem::file_size(fileMetadata.file_path);
    CHECK_EQ(fileMetadata.file_size % fileMetadata.page_size,
             size_t(0));  // should be no partial pages
    fileMetadata.num_pages = fileMetadata.file_size / fileMetadata.page_size;
  }
  return fileMetadata;
}

namespace {
constexpr unsigned file_io_thread_limit(unsigned hardware_hint) {
  return std::max(1u, hardware_hint);
}
static_assert(file_io_thread_limit(0) == 1 && file_io_thread_limit(8) == 8);

bool is_compaction_status_file(const std::string& file_name) {
  return (file_name == FileMgr::COPY_PAGES_STATUS ||
          file_name == FileMgr::UPDATE_PAGE_VISIBILITY_STATUS ||
          file_name == FileMgr::DELETE_EMPTY_FILES_STATUS);
}

constexpr char PAGE_HEADER_MANIFEST_FILENAME[] = "page_header_manifest_v1";
constexpr uint64_t PAGE_HEADER_MANIFEST_MAGIC = 0x484442464d414e49ULL;  // HDBFMANI
constexpr uint32_t PAGE_HEADER_MANIFEST_VERSION = 2;
constexpr char FILE_BUFFER_METADATA_MANIFEST_FILENAME[] =
    "file_buffer_metadata_manifest_v1";
constexpr char FILE_BUFFER_METADATA_PENDING_MANIFEST_FILENAME[] =
    "file_buffer_metadata_manifest_v1.pending";
constexpr uint64_t FILE_BUFFER_METADATA_MANIFEST_MAGIC =
    0x484442464d455441ULL;  // HDBFMETA
constexpr uint32_t FILE_BUFFER_METADATA_MANIFEST_VERSION = 2;
constexpr uint32_t FILE_BUFFER_METADATA_MANIFEST_LEGACY_VERSION = 1;
constexpr int32_t FILE_BUFFER_METADATA_MANIFEST_SIDECAR_ONLY_FILE_ID = -1;
constexpr uint64_t FILE_BUFFER_METADATA_MANIFEST_SIDECAR_ONLY_PAGE_NUM =
    std::numeric_limits<uint64_t>::max();
constexpr uint32_t MAX_MANIFEST_CHUNK_KEY_SIZE = 64;
constexpr size_t PAGE_HEADER_PROBE_BYTES = 10 * sizeof(int32_t);

size_t checked_size_add(const size_t lhs,
                        const size_t rhs,
                        const char* const description) {
  if (rhs > std::numeric_limits<size_t>::max() - lhs) {
    throw std::overflow_error(description);
  }
  return lhs + rhs;
}

size_t checked_size_multiply(const size_t lhs,
                             const size_t rhs,
                             const char* const description) {
  if (lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs) {
    throw std::overflow_error(description);
  }
  return lhs * rhs;
}

template <typename T>
void write_pod(std::ofstream& out, const T& value) {
  out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
bool read_pod(std::ifstream& in, T& value) {
  in.read(reinterpret_cast<char*>(&value), sizeof(T));
  return static_cast<bool>(in);
}

int64_t file_mtime(const std::string& file_path) {
  return static_cast<int64_t>(boost::filesystem::last_write_time(file_path));
}

struct FileChangeToken {
  uint64_t device;
  uint64_t inode;
  int64_t mtime_seconds;
  int64_t mtime_nanoseconds;
  int64_t ctime_seconds;
  int64_t ctime_nanoseconds;

  bool operator==(const FileChangeToken& that) const {
    return std::tie(device,
                    inode,
                    mtime_seconds,
                    mtime_nanoseconds,
                    ctime_seconds,
                    ctime_nanoseconds) == std::tie(that.device,
                                                   that.inode,
                                                   that.mtime_seconds,
                                                   that.mtime_nanoseconds,
                                                   that.ctime_seconds,
                                                   that.ctime_nanoseconds);
  }
};

FileChangeToken file_change_token(const std::string& file_path) {
  struct stat file_stat {};
  CHECK_EQ(::stat(file_path.c_str(), &file_stat), 0)
      << "Could not stat native data file " << file_path << ": " << std::strerror(errno);
  return {static_cast<uint64_t>(file_stat.st_dev),
          static_cast<uint64_t>(file_stat.st_ino),
          static_cast<int64_t>(file_stat.st_mtim.tv_sec),
          static_cast<int64_t>(file_stat.st_mtim.tv_nsec),
          static_cast<int64_t>(file_stat.st_ctim.tv_sec),
          static_cast<int64_t>(file_stat.st_ctim.tv_nsec)};
}

void write_file_change_token(std::ofstream& manifest_file, const FileChangeToken& token) {
  write_pod(manifest_file, token.device);
  write_pod(manifest_file, token.inode);
  write_pod(manifest_file, token.mtime_seconds);
  write_pod(manifest_file, token.mtime_nanoseconds);
  write_pod(manifest_file, token.ctime_seconds);
  write_pod(manifest_file, token.ctime_nanoseconds);
}

bool read_file_change_token(std::ifstream& manifest_file, FileChangeToken& token) {
  return read_pod(manifest_file, token.device) && read_pod(manifest_file, token.inode) &&
         read_pod(manifest_file, token.mtime_seconds) &&
         read_pod(manifest_file, token.mtime_nanoseconds) &&
         read_pod(manifest_file, token.ctime_seconds) &&
         read_pod(manifest_file, token.ctime_nanoseconds);
}

enum class ManifestFileIdentity { LegacyMtime, StrongChangeToken };

bool metadata_matches_manifest(
    std::ifstream& manifest_file,
    const std::vector<FileMetadata>& data_files,
    const ManifestFileIdentity file_identity,
    const bool require_matching_identity,
    const std::vector<HeaderInfo>* recovered_headers = nullptr) {
  uint64_t file_count = 0;
  if (!read_pod(manifest_file, file_count) || file_count > data_files.size()) {
    return false;
  }

  if (file_count < data_files.size()) {
    // Files are ordered by ID. An append after checkpoint can leave new files on
    // disk, but a durable sidecar must cover every page visible at the recovered epoch.
    const auto first_extra_id = data_files[file_count].file_id;
    if (!recovered_headers || std::any_of(recovered_headers->begin(),
                                          recovered_headers->end(),
                                          [&](const HeaderInfo& h) {
                                            return h.page.fileId >= first_extra_id;
                                          })) {
      return false;
    }
  }

  for (size_t i = 0; i < file_count; ++i) {
    const auto& data_file = data_files[i];
    int32_t file_id = -1;
    uint64_t page_size = 0;
    uint64_t file_size = 0;
    uint64_t num_pages = 0;
    int64_t mtime = 0;
    if (!read_pod(manifest_file, file_id) || !read_pod(manifest_file, page_size) ||
        !read_pod(manifest_file, file_size) || !read_pod(manifest_file, num_pages)) {
      return false;
    }

    FileChangeToken change_token{};
    if (file_identity == ManifestFileIdentity::StrongChangeToken) {
      if (!read_file_change_token(manifest_file, change_token)) {
        return false;
      }
    } else if (!read_pod(manifest_file, mtime)) {
      return false;
    }

    if (file_id != data_file.file_id || page_size != data_file.page_size ||
        file_size != data_file.file_size || num_pages != data_file.num_pages) {
      return false;
    }
    if (require_matching_identity) {
      if (file_identity == ManifestFileIdentity::StrongChangeToken) {
        if (!(change_token == file_change_token(data_file.file_path))) {
          return false;
        }
      } else if (mtime != file_mtime(data_file.file_path)) {
        return false;
      }
    }
  }

  return true;
}

void write_manifest_file_metadata(std::ofstream& manifest_file,
                                  const std::vector<FileMetadata>& data_files,
                                  const ManifestFileIdentity file_identity) {
  write_pod(manifest_file, static_cast<uint64_t>(data_files.size()));
  for (const auto& data_file : data_files) {
    write_pod(manifest_file, data_file.file_id);
    write_pod(manifest_file, static_cast<uint64_t>(data_file.page_size));
    write_pod(manifest_file, static_cast<uint64_t>(data_file.file_size));
    write_pod(manifest_file, static_cast<uint64_t>(data_file.num_pages));
    if (file_identity == ManifestFileIdentity::StrongChangeToken) {
      write_file_change_token(manifest_file, file_change_token(data_file.file_path));
    } else {
      write_pod(manifest_file, file_mtime(data_file.file_path));
    }
  }
}

std::map<ChunkKey, HeaderInfo> current_metadata_pages_by_chunk(
    const std::vector<HeaderInfo>& header_infos) {
  std::map<ChunkKey, HeaderInfo> current_metadata_pages;
  for (const auto& header_info : header_infos) {
    if (header_info.pageId != -1) {
      continue;
    }
    auto it = current_metadata_pages.find(header_info.chunkKey);
    if (it == current_metadata_pages.end() ||
        header_info.versionEpoch > it->second.versionEpoch) {
      current_metadata_pages.insert_or_assign(header_info.chunkKey, header_info);
    }
  }
  return current_metadata_pages;
}

std::set<ChunkKey> current_data_chunks(const std::vector<HeaderInfo>& header_infos) {
  std::set<ChunkKey> chunks;
  for (const auto& header_info : header_infos) {
    if (header_info.pageId >= 0) {
      chunks.emplace(header_info.chunkKey);
    }
  }
  return chunks;
}

bool is_sidecar_only_metadata_record(const int32_t file_id, const uint64_t page_num) {
  return file_id == FILE_BUFFER_METADATA_MANIFEST_SIDECAR_ONLY_FILE_ID &&
         page_num == FILE_BUFFER_METADATA_MANIFEST_SIDECAR_ONLY_PAGE_NUM;
}

std::optional<uint64_t> manifest_checksum(const std::string& path,
                                          const uint64_t byte_count) {
  constexpr uint64_t fnv_offset_basis{14695981039346656037ULL};
  constexpr uint64_t fnv_prime{1099511628211ULL};
  std::ifstream input(path, std::ios::in | std::ios::binary);
  if (!input.is_open()) {
    return std::nullopt;
  }

  uint64_t checksum = fnv_offset_basis;
  uint64_t bytes_left = byte_count;
  std::array<char, 64 * 1024> buffer{};
  while (bytes_left > 0) {
    const auto bytes_this_read =
        static_cast<std::streamsize>(std::min<uint64_t>(bytes_left, buffer.size()));
    input.read(buffer.data(), bytes_this_read);
    if (input.gcount() != bytes_this_read) {
      return std::nullopt;
    }
    for (std::streamsize i = 0; i < bytes_this_read; ++i) {
      checksum ^= static_cast<uint8_t>(buffer[static_cast<size_t>(i)]);
      checksum *= fnv_prime;
    }
    bytes_left -= static_cast<uint64_t>(bytes_this_read);
  }
  return checksum;
}

bool append_manifest_checksum(const std::string& path) {
  boost::system::error_code ec;
  const auto payload_size = boost::filesystem::file_size(path, ec);
  if (ec) {
    return false;
  }
  const auto checksum = manifest_checksum(path, payload_size);
  if (!checksum) {
    return false;
  }
  std::ofstream output(path, std::ios::out | std::ios::binary | std::ios::app);
  if (!output.is_open()) {
    return false;
  }
  write_pod(output, *checksum);
  output.close();
  return static_cast<bool>(output);
}

bool validate_manifest_checksum(std::ifstream& manifest_file, const std::string& path) {
  const auto payload_end = manifest_file.tellg();
  if (payload_end < 0) {
    return false;
  }
  uint64_t expected_checksum{0};
  if (!read_pod(manifest_file, expected_checksum)) {
    return false;
  }
  if (manifest_file.peek() != std::ifstream::traits_type::eof()) {
    return false;
  }
  const auto actual_checksum =
      manifest_checksum(path, static_cast<uint64_t>(payload_end));
  return actual_checksum && expected_checksum == *actual_checksum;
}

bool sync_file(const std::string& path) {
  FILE* file = std::fopen(path.c_str(), "rb");
  if (!file) {
    return false;
  }
  const bool synced = heavyai::fsync(fileno(file)) == 0;
  std::fclose(file);
  return synced;
}

bool sync_directory(const std::string& path) {
  const int directory_fd = ::open(path.c_str(), O_RDONLY | O_DIRECTORY);
  if (directory_fd < 0) {
    return false;
  }
  const bool synced = heavyai::fsync(directory_fd) == 0;
  ::close(directory_fd);
  return synced;
}
}  // namespace

OpenFilesResult FileMgr::openFiles(bool verify_paged_recovery) {
  OpenFilesResult result;
  result.max_file_id = -1;
  const auto clock_begin = timer_start();
  const auto thread_count = file_io_thread_limit(std::thread::hardware_concurrency());
  std::vector<std::future<std::vector<HeaderInfo>>> file_futures;
  auto scan = [&](const FileMetadata& file_metadata) {
    file_futures.emplace_back(std::async(std::launch::async, [file_metadata, this] {
      std::vector<HeaderInfo> temp_header_vec;
      openExistingFile(file_metadata.file_path,
                       file_metadata.file_id,
                       file_metadata.page_size,
                       file_metadata.num_pages,
                       temp_header_vec);
      return temp_header_vec;
    }));
    if (file_futures.size() >= thread_count) {
      processFileFutures(file_futures, result.header_infos);
    }
  };

  // A version-3 table may depend on the sidecar even after writes are disabled.
  const bool use_manifests =
      hasFileMgrKey() && (fileMgrVersion_ == SIDECAR_METADATA_FILE_MGR_VERSION ||
                          advisoryManifestEnabled(AdvisoryManifest::PageHeaders));
  if (!use_manifests) {
    boost::filesystem::directory_iterator end;
    for (boost::filesystem::directory_iterator it(fileMgrBasePath_); it != end; ++it) {
      const auto metadata = getMetadataForFile(it);
      if (metadata.is_data_file) {
        result.max_file_id = std::max(result.max_file_id, metadata.file_id);
        ++result.file_count;
        scan(metadata);
      } else if (is_compaction_status_file(it->path().filename().string())) {
        CHECK(result.compaction_status_file_name.empty());
        result.compaction_status_file_name = it->path().filename().string();
      }
    }
    processFileFutures(file_futures, result.header_infos);
    LOG(INFO) << "Completed Reading table's file metadata, Elapsed time : "
              << timer_stop(clock_begin) << "ms Epoch: " << epoch_.ceiling()
              << " files read: " << result.file_count << " table location: '"
              << fileMgrBasePath_ << "'";
    return result;
  }

  auto data_files = getSortedDataFileMetadata(result.compaction_status_file_name);
  result.file_count = data_files.size();
  for (const auto& data_file : data_files) {
    result.max_file_id = std::max(result.max_file_id, data_file.file_id);
    result.page_count = checked_size_add(
        result.page_count, data_file.num_pages, "Native data page count overflow");
  }
  result.page_header_probe_bytes = checked_size_multiply(
      result.page_count, PAGE_HEADER_PROBE_BYTES, "Native page-header probe overflow");

  if (loadPageHeaderManifest(data_files, result)) {
    if (loadFileBufferMetadataManifest(data_files, result) || !verify_paged_recovery ||
        result.header_infos.empty()) {
      return result;
    }
    // A cached inventory is enough to read, but not to change the disk format marker.
    clearFileInfos();
    result.header_infos.clear();
    result.used_page_header_manifest = false;
  }

  for (const auto& file_metadata : data_files) {
    scan(file_metadata);
  }
  processFileFutures(file_futures, result.header_infos);

  writePageHeaderManifest(data_files, result);
  loadFileBufferMetadataManifest(data_files, result);
  return result;
}

void FileMgr::clearFileInfos() {
  files_.clear();
  fileIndex_.clear();
}

void FileMgr::init(const size_t num_reader_threads, const int32_t epochOverride) {
  // if epochCeiling = -1 this means open from epoch file

  const bool dataExists = coreInit();
  if (dataExists) {
    if (epochOverride != -1) {  // if opening at specified epoch
      setEpoch(epochOverride);
    }

    const bool verify_paged_recovery =
        fileMgrVersion_ == SIDECAR_METADATA_FILE_MGR_VERSION && epochOverride == -1 &&
        !g_read_only && !g_multi_instance && maxRollbackEpochs_ == 0 &&
        epochFloor() == epoch();
    auto open_files_result = openFiles(verify_paged_recovery);
    if (!open_files_result.compaction_status_file_name.empty()) {
      resumeFileCompaction(open_files_result.compaction_status_file_name);
      clearFileInfos();
      open_files_result = openFiles(verify_paged_recovery);
      CHECK(open_files_result.compaction_status_file_name.empty());
    }

    /* Sort headerVec so that all HeaderInfos
     * from a chunk will be grouped together
     * and in order of increasing PageId
     * - Version Epoch */
    auto& header_vec = open_files_result.header_infos;
    std::sort(header_vec.begin(), header_vec.end());

    /* Goal of next section is to find sequences in the
     * sorted headerVec of the same ChunkId, which we
     * can then initiate a FileBuffer with */

    VLOG(3) << "Number of Headers in Vector: " << header_vec.size();
    if (header_vec.size() > 0) {
      auto metadata_payload_for =
          [&](const ChunkKey& chunk_key) -> const std::vector<int8_t>* {
        const auto payload_it = open_files_result.metadata_payloads.find(chunk_key);
        return payload_it == open_files_result.metadata_payloads.end()
                   ? nullptr
                   : &payload_it->second;
      };
      ChunkKey lastChunkKey = header_vec.begin()->chunkKey;
      auto startIt = header_vec.begin();

      for (auto headerIt = header_vec.begin() + 1; headerIt != header_vec.end();
           ++headerIt) {
        if (headerIt->chunkKey != lastChunkKey) {
          createBufferFromHeaders(
              lastChunkKey, startIt, headerIt, metadata_payload_for(lastChunkKey));
          lastChunkKey = headerIt->chunkKey;
          startIt = headerIt;
        }
      }
      // now need to insert last Chunk
      createBufferFromHeaders(
          lastChunkKey, startIt, header_vec.end(), metadata_payload_for(lastChunkKey));
    }
    nextFileId_ = open_files_result.max_file_id + 1;
    // The first v3 checkpoint writes its marker before committing the epoch. If
    // recovery decoded every live chunk from pages, only that marker needs undoing.
    if (verify_paged_recovery && !open_files_result.used_metadata_payload_manifest &&
        !chunkIndex_.empty() && !checkpoint_has_gdeflate_.load() &&
        std::all_of(chunkIndex_.begin(), chunkIndex_.end(), [](const auto& entry) {
          return entry.second->numMetadataPages() && !entry.second->isMissingPages();
        })) {
      syncFilesToDisk();  // Persist any page headers restored by the recovery scan first.
      setFileMgrVersion(DEFAULT_FILE_MGR_VERSION);
    }
    rollOffOldData(epoch(), true /* only checkpoint if data is rolled off */);
    incrementEpoch();
    freePages();
  } else {
    boost::filesystem::path path(fileMgrBasePath_);
    readOnlyCheck("create file", path.string());
    if (!boost::filesystem::create_directory(path)) {
      LOG(FATAL) << "Could not create data directory: " << path;
    }
    fileMgrVersion_ = DEFAULT_FILE_MGR_VERSION;
    if (epochOverride != -1) {
      epoch_.floor(epochOverride);
      epoch_.ceiling(epochOverride);
    } else {
      // These are default constructor values for epoch_, but resetting here for clarity
      epoch_.floor(0);
      epoch_.ceiling(0);
    }
    createEpochFile(EPOCH_FILENAME);
    writeAndSyncVersionToDisk(FILE_MGR_VERSION_FILENAME, fileMgrVersion_);
    incrementEpoch();
  }

  initializeNumThreads(num_reader_threads);
  isFullyInitted_ = true;
}

namespace {
bool is_metadata_file(size_t file_size,
                      size_t page_size,
                      size_t metadata_page_size,
                      size_t num_pages_per_metadata_file) {
  return (file_size == (metadata_page_size * num_pages_per_metadata_file) &&
          page_size == metadata_page_size);
}
}  // namespace

StorageStats FileMgr::getStorageStats() const {
  StorageStats storage_stats;
  setDataAndMetadataFileStats(storage_stats);
  if (isFullyInitted_) {
    storage_stats.fragment_count = getFragmentCount();
  }
  return storage_stats;
}

void FileMgr::setDataAndMetadataFileStats(StorageStats& storage_stats) const {
  heavyai::shared_lock<heavyai::shared_mutex> read_lock(files_rw_mutex_);
  if (!isFullyInitted_) {
    CHECK(!fileMgrBasePath_.empty());
    boost::filesystem::path path(fileMgrBasePath_);
    if (boost::filesystem::exists(path)) {
      if (!boost::filesystem::is_directory(path)) {
        LOG(FATAL) << "getStorageStats: Specified path '" << fileMgrBasePath_
                   << "' for table data is not a directory.";
      }

      storage_stats.epoch = lastCheckpointedEpoch();
      storage_stats.epoch_floor = epochFloor();
      boost::filesystem::directory_iterator
          endItr;  // default construction yields past-the-end
      for (boost::filesystem::directory_iterator fileIt(path); fileIt != endItr;
           ++fileIt) {
        FileMetadata file_metadata = getMetadataForFile(fileIt);
        if (file_metadata.is_data_file) {
          if (is_metadata_file(file_metadata.file_size,
                               file_metadata.page_size,
                               metadata_page_size_,
                               num_pages_per_metadata_file_)) {
            storage_stats.metadata_file_count++;
            storage_stats.total_metadata_file_size += file_metadata.file_size;
            storage_stats.total_metadata_page_count += file_metadata.num_pages;
          } else {
            storage_stats.data_file_count++;
            storage_stats.total_data_file_size += file_metadata.file_size;
            storage_stats.total_data_page_count += file_metadata.num_pages;
          }
        }
      }
    }
  } else {
    storage_stats.epoch = lastCheckpointedEpoch();
    storage_stats.epoch_floor = epochFloor();
    storage_stats.total_free_metadata_page_count = 0;
    storage_stats.total_free_data_page_count = 0;

    // We already initialized this table so take the faster path of walking through the
    // FileInfo objects and getting metadata from there
    for (const auto& file_info_entry : files_) {
      const auto file_info = file_info_entry.second.get();
      if (is_metadata_file(file_info->size(),
                           file_info->pageSize,
                           metadata_page_size_,
                           num_pages_per_metadata_file_)) {
        storage_stats.metadata_file_count++;
        storage_stats.total_metadata_file_size +=
            file_info->pageSize * file_info->numPages;
        storage_stats.total_metadata_page_count += file_info->numPages;
        storage_stats.total_free_metadata_page_count.value() +=
            file_info->freePages.size();
      } else {
        storage_stats.data_file_count++;
        storage_stats.total_data_file_size += file_info->pageSize * file_info->numPages;
        storage_stats.total_data_page_count += file_info->numPages;
        storage_stats.total_free_data_page_count.value() += file_info->freePages.size();
      }
    }
  }
}

uint32_t FileMgr::getFragmentCount() const {
  heavyai::shared_lock<heavyai::TrackedSharedMutex> chunk_index_read_lock(chunkIndexMutex_);
  std::set<int32_t> fragment_ids;
  for (const auto& [chunk_key, file_buffer] : chunkIndex_) {
    fragment_ids.emplace(chunk_key[CHUNK_KEY_FRAGMENT_IDX]);
  }
  return static_cast<uint32_t>(fragment_ids.size());
}

void FileMgr::processFileFutures(
    std::vector<std::future<std::vector<HeaderInfo>>>& file_futures,
    std::vector<HeaderInfo>& headerVec) {
  for (auto& file_future : file_futures) {
    file_future.wait();
  }
  // concatenate the vectors after thread completes
  for (auto& file_future : file_futures) {
    auto tempHeaderVec = file_future.get();
    headerVec.insert(headerVec.end(), tempHeaderVec.begin(), tempHeaderVec.end());
  }
  file_futures.clear();
}

std::vector<FileMetadata> FileMgr::getSortedDataFileMetadata(
    std::string& compaction_status_file_name) const {
  std::vector<FileMetadata> data_files;
  boost::filesystem::directory_iterator end_itr;
  boost::filesystem::path path(fileMgrBasePath_);
  for (boost::filesystem::directory_iterator file_it(path); file_it != end_itr;
       ++file_it) {
    if (is_compaction_status_file(file_it->path().filename().string())) {
      CHECK(compaction_status_file_name.empty());
      compaction_status_file_name = file_it->path().filename().string();
    }

    FileMetadata file_metadata = getMetadataForFile(file_it);
    if (file_metadata.is_data_file) {
      data_files.emplace_back(std::move(file_metadata));
    }
  }

  std::sort(data_files.begin(), data_files.end(), [](const auto& lhs, const auto& rhs) {
    if (lhs.file_id != rhs.file_id) {
      return lhs.file_id < rhs.file_id;
    }
    if (lhs.page_size != rhs.page_size) {
      return lhs.page_size < rhs.page_size;
    }
    return lhs.file_path < rhs.file_path;
  });
  return data_files;
}

bool FileMgr::advisoryManifestEnabled(AdvisoryManifest kind) const {
  if (!g_enable_file_mgr_manifests || g_multi_instance || !hasFileMgrKey()) {
    return false;
  }
  const auto policy = table_metadata_policy_.load();
  return policy == TableMetadataPolicy::SidecarCache ||
         (kind == AdvisoryManifest::PageHeaders &&
          policy == TableMetadataPolicy::SidecarOnly &&
          fileMgrVersion_ == SIDECAR_METADATA_FILE_MGR_VERSION);
}

bool FileMgr::loadPageHeaderManifest(const std::vector<FileMetadata>& data_files,
                                     OpenFilesResult& result) {
  if (!advisoryManifestEnabled(AdvisoryManifest::PageHeaders) ||
      !result.compaction_status_file_name.empty()) {
    return false;
  }

  const auto manifest_path = getFilePath(PAGE_HEADER_MANIFEST_FILENAME);
  if (!boost::filesystem::exists(manifest_path)) {
    return false;
  }

  auto invalid_manifest = [](const std::string&) { return false; };

  std::ifstream manifest_file{manifest_path.string(), std::ios::in | std::ios::binary};
  if (!manifest_file.is_open()) {
    return invalid_manifest("could not open manifest file");
  }

  uint64_t magic = 0;
  uint32_t version = 0;
  int32_t db_version = 0;
  int32_t file_mgr_version = 0;
  int32_t manifest_epoch = 0;
  int32_t manifest_epoch_floor = 0;
  if (!read_pod(manifest_file, magic) || !read_pod(manifest_file, version) ||
      !read_pod(manifest_file, db_version) ||
      !read_pod(manifest_file, file_mgr_version) ||
      !read_pod(manifest_file, manifest_epoch) ||
      !read_pod(manifest_file, manifest_epoch_floor)) {
    return invalid_manifest("truncated manifest header");
  }

  if (magic != PAGE_HEADER_MANIFEST_MAGIC || version != PAGE_HEADER_MANIFEST_VERSION ||
      db_version != kDbVersion || file_mgr_version != fileMgrVersion_ ||
      manifest_epoch != epoch() || manifest_epoch_floor != epochFloor()) {
    return invalid_manifest("version or epoch mismatch");
  }

  if (!metadata_matches_manifest(manifest_file,
                                 data_files,
                                 ManifestFileIdentity::StrongChangeToken,
                                 true /* require_matching_identity */)) {
    return invalid_manifest("data file metadata mismatch");
  }

  uint64_t header_count = 0;
  if (!read_pod(manifest_file, header_count) || header_count > result.page_count) {
    return invalid_manifest("invalid header count");
  }

  std::map<int32_t, const FileMetadata*> data_file_by_id;
  for (const auto& data_file : data_files) {
    data_file_by_id.emplace(data_file.file_id, &data_file);
  }

  std::vector<HeaderInfo> header_infos;
  header_infos.reserve(header_count);
  std::set<std::pair<int32_t, uint64_t>> physical_pages;
  std::map<ChunkKey, std::set<int32_t>> logical_data_page_ids;
  for (uint64_t header_idx = 0; header_idx < header_count; ++header_idx) {
    uint32_t chunk_key_size = 0;
    if (!read_pod(manifest_file, chunk_key_size) || chunk_key_size == 0 ||
        chunk_key_size > MAX_MANIFEST_CHUNK_KEY_SIZE) {
      return invalid_manifest("invalid chunk key size");
    }

    ChunkKey chunk_key(chunk_key_size);
    manifest_file.read(reinterpret_cast<char*>(chunk_key.data()),
                       static_cast<std::streamsize>(chunk_key_size * sizeof(int32_t)));
    int32_t page_id = -1;
    int32_t version_epoch = -1;
    int32_t file_id = -1;
    uint64_t page_num = 0;
    if (!manifest_file || !read_pod(manifest_file, page_id) ||
        !read_pod(manifest_file, version_epoch) || !read_pod(manifest_file, file_id) ||
        !read_pod(manifest_file, page_num)) {
      return invalid_manifest("truncated header records");
    }

    if (chunk_key.size() <= CHUNK_KEY_TABLE_IDX ||
        chunk_key[CHUNK_KEY_DB_IDX] != fileMgrKey_.first ||
        chunk_key[CHUNK_KEY_TABLE_IDX] != fileMgrKey_.second || page_id < -1 ||
        version_epoch < 0) {
      return invalid_manifest("invalid logical page identity");
    }

    const auto file_it = data_file_by_id.find(file_id);
    if (file_it == data_file_by_id.end() || page_num >= file_it->second->num_pages ||
        version_epoch > epoch()) {
      return invalid_manifest("header record does not match current file layout");
    }
    const auto raw_header_bytes =
        (static_cast<size_t>(chunk_key_size) + 3) * sizeof(int32_t);
    const auto aligned_header_bytes =
        ((raw_header_bytes + FileBuffer::kHeaderBufferOffset - 1) /
         FileBuffer::kHeaderBufferOffset) *
        FileBuffer::kHeaderBufferOffset;
    if (aligned_header_bytes >= file_it->second->page_size ||
        (page_id == -1 && file_it->second->page_size != metadata_page_size_) ||
        !physical_pages.emplace(file_id, page_num).second) {
      return invalid_manifest("invalid or duplicate physical page record");
    }
    if (page_id >= 0) {
      logical_data_page_ids[chunk_key].insert(page_id);
    }

    header_infos.emplace_back(
        chunk_key, page_id, version_epoch, Page(file_id, static_cast<size_t>(page_num)));
  }

  for (const auto& [chunk_key, page_ids] : logical_data_page_ids) {
    int32_t expected_page_id = 0;
    for (const auto page_id : page_ids) {
      if (page_id != expected_page_id++) {
        return invalid_manifest("non-contiguous logical page records");
      }
    }
  }

  if (!validate_manifest_checksum(manifest_file, manifest_path.string())) {
    return invalid_manifest("manifest checksum mismatch");
  }

  openExistingFilesFromManifest(data_files, header_infos);
  result.header_infos = std::move(header_infos);
  result.used_page_header_manifest = true;

  return true;
}

void FileMgr::writePageHeaderManifest(const std::vector<FileMetadata>& data_files,
                                      const OpenFilesResult& result) const {
  if (!advisoryManifestEnabled(AdvisoryManifest::PageHeaders) || g_read_only ||
      !result.compaction_status_file_name.empty()) {
    return;
  }

  const auto manifest_path = getFilePath(PAGE_HEADER_MANIFEST_FILENAME);
  const auto tmp_manifest_path =
      getFilePath(std::string(PAGE_HEADER_MANIFEST_FILENAME) + ".tmp");
  std::ofstream manifest_file{tmp_manifest_path.string(),
                              std::ios::out | std::ios::binary | std::ios::trunc};
  if (!manifest_file.is_open()) {
    LOG(WARNING) << "Could not create page header manifest: " << tmp_manifest_path;
    return;
  }

  write_pod(manifest_file, PAGE_HEADER_MANIFEST_MAGIC);
  write_pod(manifest_file, PAGE_HEADER_MANIFEST_VERSION);
  write_pod(manifest_file, kDbVersion);
  write_pod(manifest_file, fileMgrVersion_);
  write_pod(manifest_file, epoch());
  write_pod(manifest_file, epochFloor());

  write_manifest_file_metadata(
      manifest_file, data_files, ManifestFileIdentity::StrongChangeToken);

  const uint64_t header_count = result.header_infos.size();
  write_pod(manifest_file, header_count);
  for (const auto& header_info : result.header_infos) {
    const uint32_t chunk_key_size = header_info.chunkKey.size();
    write_pod(manifest_file, chunk_key_size);
    manifest_file.write(reinterpret_cast<const char*>(header_info.chunkKey.data()),
                        static_cast<std::streamsize>(chunk_key_size * sizeof(int32_t)));
    write_pod(manifest_file, header_info.pageId);
    write_pod(manifest_file, header_info.versionEpoch);
    write_pod(manifest_file, header_info.page.fileId);
    write_pod(manifest_file, static_cast<uint64_t>(header_info.page.pageNum));
  }

  manifest_file.close();
  if (!manifest_file) {
    LOG(WARNING) << "Could not write complete page header manifest: "
                 << tmp_manifest_path;
    boost::filesystem::remove(tmp_manifest_path);
    return;
  }
  if (!append_manifest_checksum(tmp_manifest_path.string())) {
    LOG(WARNING) << "Could not checksum page header manifest: " << tmp_manifest_path;
    boost::filesystem::remove(tmp_manifest_path);
    return;
  }

  boost::system::error_code ec;
  boost::filesystem::remove(manifest_path, ec);
  ec.clear();
  boost::filesystem::rename(tmp_manifest_path, manifest_path, ec);
  if (ec) {
    LOG(WARNING) << "Could not publish page header manifest '" << manifest_path
                 << "': " << ec.message();
    boost::filesystem::remove(tmp_manifest_path);
    return;
  }
}

bool FileMgr::loadFileBufferMetadataManifest(const std::vector<FileMetadata>& data_files,
                                             OpenFilesResult& result) {
  if (!hasFileMgrKey() ||
      (fileMgrVersion_ != SIDECAR_METADATA_FILE_MGR_VERSION &&
       !advisoryManifestEnabled(AdvisoryManifest::FileBufferMetadata)) ||
      !result.compaction_status_file_name.empty() || result.header_infos.empty()) {
    return false;
  }

  const auto manifest_path = getFilePath(FILE_BUFFER_METADATA_MANIFEST_FILENAME).string();
  const auto pending_manifest_path =
      getFilePath(FILE_BUFFER_METADATA_PENDING_MANIFEST_FILENAME).string();
  std::string rejections;
  if (loadFileBufferMetadataManifestAtPath(
          data_files, manifest_path, result, rejections)) {
    if (!g_read_only && !g_multi_instance &&
        boost::filesystem::exists(pending_manifest_path)) {
      boost::filesystem::remove(pending_manifest_path);
      sync_directory(fileMgrBasePath_);
    }
    return true;
  }

  if (loadFileBufferMetadataManifestAtPath(
          data_files, pending_manifest_path, result, rejections)) {
    if (!g_read_only && !g_multi_instance) {
      must_publish_committed_metadata_ =
          !publishPendingFileBufferMetadataManifest() &&
          fileMgrVersion_ == SIDECAR_METADATA_FILE_MGR_VERSION;
    }
    return true;
  }
  // A rejected optional manifest can still be recovered from physical metadata pages.
  if (!rejections.empty()) {
    const auto metadata_pages = current_metadata_pages_by_chunk(result.header_infos);
    for (const auto& header : result.header_infos) {
      if (header.pageId >= 0 && !metadata_pages.count(header.chunkKey)) {
        throw std::runtime_error("Missing durable FileBuffer metadata for chunk " +
                                 show_chunk(header.chunkKey) + rejections);
      }
    }
  }
  return false;
}

bool FileMgr::loadFileBufferMetadataManifestAtPath(
    const std::vector<FileMetadata>& data_files,
    const std::string& manifest_path,
    OpenFilesResult& result,
    std::string& rejections) {
  if (!boost::filesystem::exists(manifest_path)) {
    return false;
  }

  auto invalid_manifest = [&](const char* reason) {
    rejections += "; rejected " + manifest_path + ": " + reason;
    return false;
  };

  std::ifstream manifest_file{manifest_path, std::ios::in | std::ios::binary};
  if (!manifest_file.is_open()) {
    return invalid_manifest("could not open manifest file");
  }

  uint64_t magic = 0;
  uint32_t version = 0;
  int32_t db_version = 0;
  int32_t file_mgr_version = 0;
  int32_t manifest_epoch = 0;
  int32_t manifest_epoch_floor = 0;
  if (!read_pod(manifest_file, magic) || !read_pod(manifest_file, version) ||
      !read_pod(manifest_file, db_version) ||
      !read_pod(manifest_file, file_mgr_version) ||
      !read_pod(manifest_file, manifest_epoch) ||
      !read_pod(manifest_file, manifest_epoch_floor)) {
    return invalid_manifest("truncated manifest header");
  }

  if (magic != FILE_BUFFER_METADATA_MANIFEST_MAGIC ||
      (version != FILE_BUFFER_METADATA_MANIFEST_LEGACY_VERSION &&
       version != FILE_BUFFER_METADATA_MANIFEST_VERSION) ||
      db_version != kDbVersion || file_mgr_version != fileMgrVersion_ ||
      manifest_epoch != epoch() || manifest_epoch_floor != epochFloor()) {
    return invalid_manifest("version or epoch mismatch");
  }

  if (!metadata_matches_manifest(manifest_file,
                                 data_files,
                                 ManifestFileIdentity::LegacyMtime,
                                 false /* require_matching_identity */,
                                 fileMgrVersion_ == SIDECAR_METADATA_FILE_MGR_VERSION
                                     ? &result.header_infos
                                     : nullptr)) {
    return invalid_manifest("data file metadata mismatch");
  }

  const auto current_metadata_pages =
      current_metadata_pages_by_chunk(result.header_infos);
  const auto current_chunks_with_data_pages = current_data_chunks(result.header_infos);
  std::set<ChunkKey> expected_chunks;
  for (const auto& [chunk_key, unused] : current_metadata_pages) {
    expected_chunks.insert(chunk_key);
  }
  expected_chunks.insert(current_chunks_with_data_pages.begin(),
                         current_chunks_with_data_pages.end());

  uint64_t record_count = 0;
  if (!read_pod(manifest_file, record_count) || record_count != expected_chunks.size()) {
    return invalid_manifest("invalid metadata record count");
  }

  ChunkMetadataPayloadMap payloads;
  for (uint64_t record_idx = 0; record_idx < record_count; ++record_idx) {
    uint32_t chunk_key_size = 0;
    if (!read_pod(manifest_file, chunk_key_size) || chunk_key_size == 0 ||
        chunk_key_size > MAX_MANIFEST_CHUNK_KEY_SIZE) {
      return invalid_manifest("invalid chunk key size");
    }

    ChunkKey chunk_key(chunk_key_size);
    manifest_file.read(reinterpret_cast<char*>(chunk_key.data()),
                       static_cast<std::streamsize>(chunk_key_size * sizeof(int32_t)));
    if (!manifest_file || chunk_key.size() <= CHUNK_KEY_TABLE_IDX ||
        chunk_key[CHUNK_KEY_DB_IDX] != fileMgrKey_.first ||
        chunk_key[CHUNK_KEY_TABLE_IDX] != fileMgrKey_.second ||
        expected_chunks.find(chunk_key) == expected_chunks.end()) {
      return invalid_manifest("invalid metadata chunk identity");
    }

    int32_t version_epoch = -1;
    int32_t file_id = -1;
    uint64_t page_num = 0;
    uint64_t payload_size = 0;
    if (!manifest_file || !read_pod(manifest_file, version_epoch) ||
        !read_pod(manifest_file, file_id) || !read_pod(manifest_file, page_num) ||
        !read_pod(manifest_file, payload_size)) {
      return invalid_manifest("truncated metadata record");
    }

    const auto max_payload_size =
        is_sidecar_only_metadata_record(file_id, page_num) &&
                file_mgr_version == SIDECAR_METADATA_FILE_MGR_VERSION
            ? static_cast<uint64_t>(MAX_SIDECAR_METADATA_PAYLOAD_SIZE)
            : static_cast<uint64_t>(metadata_page_size_);
    if (payload_size == 0 || payload_size > max_payload_size ||
        payload_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      return invalid_manifest("invalid metadata payload size");
    }

    std::vector<int8_t> payload(payload_size);
    manifest_file.read(reinterpret_cast<char*>(payload.data()),
                       static_cast<std::streamsize>(payload_size));
    if (!manifest_file) {
      return invalid_manifest("truncated metadata payload");
    }

    if (is_sidecar_only_metadata_record(file_id, page_num)) {
      if (file_mgr_version != SIDECAR_METADATA_FILE_MGR_VERSION) {
        return invalid_manifest(
            "sidecar-only metadata record requires the sidecar FileMgr version");
      }
      if (current_chunks_with_data_pages.find(chunk_key) ==
              current_chunks_with_data_pages.end() ||
          current_metadata_pages.find(chunk_key) != current_metadata_pages.end()) {
        return invalid_manifest("sidecar-only metadata record has no data pages");
      }
      if (version_epoch != manifest_epoch) {
        return invalid_manifest("sidecar-only metadata record epoch mismatch");
      }
    } else {
      const auto current_page_it = current_metadata_pages.find(chunk_key);
      if (current_page_it == current_metadata_pages.end()) {
        return invalid_manifest("metadata record has no matching chunk");
      }
      const auto& current_page = current_page_it->second;
      if (current_page.versionEpoch != version_epoch ||
          current_page.page.fileId != file_id || current_page.page.pageNum != page_num) {
        return invalid_manifest("metadata record does not match current metadata page");
      }
    }
    if (!payloads.emplace(std::move(chunk_key), std::move(payload)).second) {
      return invalid_manifest("duplicate metadata record");
    }
  }

  if (version == FILE_BUFFER_METADATA_MANIFEST_VERSION &&
      !validate_manifest_checksum(manifest_file, manifest_path)) {
    return invalid_manifest("manifest checksum mismatch");
  }
  if (version == FILE_BUFFER_METADATA_MANIFEST_LEGACY_VERSION &&
      manifest_file.peek() != std::ifstream::traits_type::eof()) {
    return invalid_manifest("unexpected trailing manifest data");
  }

  result.metadata_payloads = std::move(payloads);
  result.used_metadata_payload_manifest = true;

  return true;
}

bool FileMgr::writeFileBufferMetadataManifest(const std::vector<FileMetadata>& data_files,
                                              const int32_t manifest_epoch,
                                              const int32_t layout_version,
                                              const std::string& manifest_path) const {
  if (!hasFileMgrKey() || g_read_only || g_multi_instance || data_files.empty()) {
    return false;
  }

  const auto tmp_manifest_path = manifest_path + ".tmp";
  std::ofstream manifest_file{tmp_manifest_path,
                              std::ios::out | std::ios::binary | std::ios::trunc};
  if (!manifest_file.is_open()) {
    LOG(WARNING) << "Could not create FileBuffer metadata manifest: "
                 << tmp_manifest_path;
    return false;
  }

  write_pod(manifest_file, FILE_BUFFER_METADATA_MANIFEST_MAGIC);
  write_pod(manifest_file, FILE_BUFFER_METADATA_MANIFEST_VERSION);
  write_pod(manifest_file, kDbVersion);
  write_pod(manifest_file, layout_version);
  write_pod(manifest_file, manifest_epoch);
  write_pod(manifest_file, epochFloor());
  // This is the durable metadata-sidecar format, not a disposable cache. Preserve its
  // version-1 file identity layout so existing sidecar-only tables remain readable.
  write_manifest_file_metadata(
      manifest_file, data_files, ManifestFileIdentity::LegacyMtime);

  heavyai::shared_lock<heavyai::TrackedSharedMutex> chunk_index_read_lock(chunkIndexMutex_);
  const uint64_t record_count = chunkIndex_.size();
  write_pod(manifest_file, record_count);
  for (const auto& [chunk_key, buffer] : chunkIndex_) {
    const bool sidecar_only_metadata = buffer->usesMetadataSidecarOnly();
    const bool has_metadata_page = !buffer->metadataPages_.pageVersions.empty();
    if (sidecar_only_metadata == has_metadata_page) {
      LOG(WARNING) << "Cannot write FileBuffer metadata manifest for chunk with "
                   << "inconsistent metadata layout: " << show_chunk(chunk_key);
      boost::filesystem::remove(tmp_manifest_path);
      return false;
    }

    const auto payload = buffer->serializeMetadataPayload();
    const uint32_t chunk_key_size = chunk_key.size();
    CHECK_LE(chunk_key_size, MAX_MANIFEST_CHUNK_KEY_SIZE);
    write_pod(manifest_file, chunk_key_size);
    manifest_file.write(reinterpret_cast<const char*>(chunk_key.data()),
                        static_cast<std::streamsize>(chunk_key_size * sizeof(int32_t)));
    if (sidecar_only_metadata) {
      write_pod(manifest_file, manifest_epoch);
      write_pod(manifest_file, FILE_BUFFER_METADATA_MANIFEST_SIDECAR_ONLY_FILE_ID);
      write_pod(manifest_file, FILE_BUFFER_METADATA_MANIFEST_SIDECAR_ONLY_PAGE_NUM);
    } else {
      const auto current_metadata_page = buffer->metadataPages_.current();
      write_pod(manifest_file, current_metadata_page.epoch);
      write_pod(manifest_file, current_metadata_page.page.fileId);
      write_pod(manifest_file, static_cast<uint64_t>(current_metadata_page.page.pageNum));
    }
    write_pod(manifest_file, static_cast<uint64_t>(payload.size()));
    manifest_file.write(reinterpret_cast<const char*>(payload.data()),
                        static_cast<std::streamsize>(payload.size()));
  }
  chunk_index_read_lock.unlock();

  manifest_file.close();
  if (!manifest_file) {
    LOG(WARNING) << "Could not write complete FileBuffer metadata manifest: "
                 << tmp_manifest_path;
    boost::filesystem::remove(tmp_manifest_path);
    return false;
  }
  if (!append_manifest_checksum(tmp_manifest_path)) {
    LOG(WARNING) << "Could not checksum FileBuffer metadata manifest: "
                 << tmp_manifest_path;
    boost::filesystem::remove(tmp_manifest_path);
    return false;
  }
  if (!sync_file(tmp_manifest_path)) {
    LOG(WARNING) << "Could not sync FileBuffer metadata manifest: " << tmp_manifest_path;
    boost::filesystem::remove(tmp_manifest_path);
    return false;
  }

  boost::system::error_code ec;
  boost::filesystem::rename(tmp_manifest_path, manifest_path, ec);
  if (ec) {
    LOG(WARNING) << "Could not publish FileBuffer metadata manifest '" << manifest_path
                 << "': " << ec.message();
    boost::filesystem::remove(tmp_manifest_path);
    return false;
  }
  if (!sync_directory(fileMgrBasePath_)) {
    LOG(WARNING) << "Could not sync FileBuffer metadata manifest directory: "
                 << fileMgrBasePath_;
    return false;
  }
  return true;
}

bool FileMgr::writePendingFileBufferMetadataManifest(const int32_t manifest_epoch,
                                                     const int32_t layout_version) const {
  std::string compaction_status_file_name;
  const auto data_files = getSortedDataFileMetadata(compaction_status_file_name);
  if (!compaction_status_file_name.empty()) {
    return false;
  }
  return writeFileBufferMetadataManifest(
      data_files,
      manifest_epoch,
      layout_version,
      getFilePath(FILE_BUFFER_METADATA_PENDING_MANIFEST_FILENAME).string());
}

bool FileMgr::publishPendingFileBufferMetadataManifest() const {
  if (g_read_only || g_multi_instance) {
    return false;
  }

  const auto pending_manifest_path =
      getFilePath(FILE_BUFFER_METADATA_PENDING_MANIFEST_FILENAME);
  if (!boost::filesystem::exists(pending_manifest_path)) {
    // A prior rename may have succeeded but the directory sync failed.
    return boost::filesystem::exists(
               getFilePath(FILE_BUFFER_METADATA_MANIFEST_FILENAME)) &&
           sync_directory(fileMgrBasePath_);
  }

  const auto manifest_path = getFilePath(FILE_BUFFER_METADATA_MANIFEST_FILENAME);
  boost::system::error_code ec;
  boost::filesystem::rename(pending_manifest_path, manifest_path, ec);
  if (ec) {
    LOG(WARNING) << "Could not publish pending FileBuffer metadata manifest '"
                 << pending_manifest_path << "': " << ec.message();
    return false;
  }
  if (!sync_directory(fileMgrBasePath_)) {
    LOG(WARNING) << "Could not sync FileBuffer metadata manifest directory: "
                 << fileMgrBasePath_;
    return false;
  }
  return true;
}

bool FileMgr::hasSidecarOnlyFileBufferMetadata() const {
  heavyai::shared_lock<heavyai::TrackedSharedMutex> chunk_index_read_lock(chunkIndexMutex_);
  return std::any_of(chunkIndex_.begin(), chunkIndex_.end(), [](const auto& entry) {
    return entry.second->usesMetadataSidecarOnly();
  });
}

bool FileMgr::willUseSidecarOnlyFileBufferMetadata() const {
  heavyai::shared_lock<heavyai::TrackedSharedMutex> chunk_index_read_lock(chunkIndexMutex_);
  return std::any_of(chunkIndex_.begin(), chunkIndex_.end(), [](const auto& entry) {
    return entry.second->canWriteMetadataSidecarOnly();
  });
}

bool FileMgr::hasGdeflateStorageForRollback() const {
  if (!may_have_gdeflate_.load()) {
    return false;
  }
  // A dirty replacement or deletion may already have hidden the durable codec.
  if (checkpoint_has_gdeflate_.load()) {
    return true;
  }
  heavyai::shared_lock<heavyai::TrackedSharedMutex> lock(chunkIndexMutex_);
  return std::any_of(chunkIndex_.begin(), chunkIndex_.end(), [](const auto& entry) {
    const auto& buf = *entry.second;
    return buf.isGdeflateStorageCompressed() ||
           (buf.pendingStorageCompressionConfig_ &&
            buf.pendingStorageCompressionConfig_->codec == "gdeflate") ||
           (buf.initial_storage_compression_ &&
            buf.initial_storage_compression_->codec == "gdeflate");
  });
}

void FileMgr::setFileMgrVersion(const int32_t version) {
  CHECK_GE(version, DEFAULT_FILE_MGR_VERSION);
  CHECK_LE(version, LATEST_FILE_MGR_VERSION);
  if (fileMgrVersion_ == version) {
    return;
  }
  writeAndSyncVersionToDisk(FILE_MGR_VERSION_FILENAME, version);
  fileMgrVersion_ = version;
}

void FileMgr::openExistingFilesFromManifest(const std::vector<FileMetadata>& data_files,
                                            const std::vector<HeaderInfo>& header_infos) {
  std::map<int32_t, std::vector<uint8_t>> used_pages_by_file;
  for (const auto& data_file : data_files) {
    used_pages_by_file.emplace(data_file.file_id,
                               std::vector<uint8_t>(data_file.num_pages, 0));
  }

  for (const auto& header_info : header_infos) {
    auto& used_pages = used_pages_by_file.at(header_info.page.fileId);
    CHECK_LT(header_info.page.pageNum, used_pages.size());
    used_pages[header_info.page.pageNum] = 1;
  }

  heavyai::unique_lock<heavyai::shared_mutex> write_lock(files_rw_mutex_);
  for (const auto& data_file : data_files) {
    FILE* f = open(data_file.file_path);
    auto file_info = std::make_shared<FileInfo>(this,
                                                data_file.file_id,
                                                f,
                                                data_file.page_size,
                                                data_file.num_pages,
                                                data_file.file_path,
                                                false);
    const auto& used_pages = used_pages_by_file.at(data_file.file_id);
    for (size_t page_num = 0; page_num < used_pages.size(); ++page_num) {
      if (!used_pages[page_num]) {
        file_info->freePages.insert(page_num);
      }
    }

    CHECK(files_.find(data_file.file_id) == files_.end()) << "Attempting to re-open file";
    files_.emplace(data_file.file_id, std::move(file_info));
    fileIndex_.insert(std::pair<size_t, int32_t>(data_file.page_size, data_file.file_id));
  }
}

void FileMgr::init(const std::string& dataPathToConvertFrom,
                   const int32_t epochOverride) {
  int32_t converted_data_epoch = 0;
  boost::filesystem::path path(dataPathToConvertFrom);
  if (boost::filesystem::exists(path)) {
    if (!boost::filesystem::is_directory(path)) {
      LOG(FATAL) << "Specified path `" << path << "` is not a directory.";
    }
    openAndReadEpochFile(EPOCH_FILENAME);

    if (epochOverride != -1) {  // if opening at previous epoch
      setEpoch(epochOverride);
    }

    boost::filesystem::directory_iterator
        endItr;  // default construction yields past-the-end
    int32_t maxFileId = -1;
    const auto thread_count = file_io_thread_limit(std::thread::hardware_concurrency());
    std::vector<HeaderInfo> headerVec;
    std::vector<std::future<std::vector<HeaderInfo>>> file_futures;
    for (boost::filesystem::directory_iterator fileIt(path); fileIt != endItr; ++fileIt) {
      FileMetadata fileMetadata = getMetadataForFile(fileIt);
      if (fileMetadata.is_data_file) {
        maxFileId = std::max(maxFileId, fileMetadata.file_id);
        file_futures.emplace_back(std::async(std::launch::async, [fileMetadata, this] {
          std::vector<HeaderInfo> tempHeaderVec;
          openExistingFile(fileMetadata.file_path,
                           fileMetadata.file_id,
                           fileMetadata.page_size,
                           fileMetadata.num_pages,
                           tempHeaderVec);
          return tempHeaderVec;
        }));
        if (file_futures.size() >= thread_count) {
          processFileFutures(file_futures, headerVec);
        }
      }
    }

    if (file_futures.size() > 0) {
      processFileFutures(file_futures, headerVec);
    }

    /* Sort headerVec so that all HeaderInfos
     * from a chunk will be grouped together
     * and in order of increasing PageId
     * - Version Epoch */

    std::sort(headerVec.begin(), headerVec.end());

    /* Goal of next section is to find sequences in the
     * sorted headerVec of the same ChunkId, which we
     * can then initiate a FileBuffer with */

    if (headerVec.size() > 0) {
      ChunkKey lastChunkKey = headerVec.begin()->chunkKey;
      auto startIt = headerVec.begin();

      for (auto headerIt = headerVec.begin() + 1; headerIt != headerVec.end();
           ++headerIt) {
        if (headerIt->chunkKey != lastChunkKey) {
          FileMgr* c_fm_ = gfm_->getFileMgr(lastChunkKey);
          CHECK(c_fm_);
          auto srcBuf = createBufferFromHeaders(lastChunkKey, startIt, headerIt);
          auto destBuf = c_fm_->createBuffer(lastChunkKey, srcBuf->pageSize());
          destBuf->syncEncoder(srcBuf);
          destBuf->setSize(srcBuf->size());
          destBuf->setDirty();  // this needs to be set to force writing out metadata
                                // files from "checkpoint()" call

          size_t totalNumPages = srcBuf->getMultiPage().size();
          for (size_t pageNum = 0; pageNum < totalNumPages; pageNum++) {
            Page srcPage = srcBuf->getMultiPage()[pageNum].current().page;
            Page destPage = c_fm_->requestFreePage(
                srcBuf->pageSize(),
                false);  // may modify and use api "FileBuffer::addNewMultiPage" instead
            MultiPage multiPage(srcBuf->pageSize());
            multiPage.push(destPage, converted_data_epoch);
            destBuf->multiPages_.push_back(multiPage);
            size_t reservedHeaderSize = srcBuf->reservedHeaderSize();
            copyPage(
                srcPage, c_fm_, destPage, reservedHeaderSize, srcBuf->pageDataSize(), 0);
            destBuf->writeHeader(destPage, pageNum, converted_data_epoch, false);
          }
          lastChunkKey = headerIt->chunkKey;
          startIt = headerIt;
        }
      }

      // now need to insert last Chunk
      FileMgr* c_fm_ = gfm_->getFileMgr(lastChunkKey);
      auto srcBuf = createBufferFromHeaders(lastChunkKey, startIt, headerVec.end());
      auto destBuf = c_fm_->createBuffer(lastChunkKey, srcBuf->pageSize());
      destBuf->syncEncoder(srcBuf);
      destBuf->setSize(srcBuf->size());
      destBuf->setDirty();  // this needs to be set to write out metadata file from the
                            // "checkpoint()" call

      size_t totalNumPages = srcBuf->getMultiPage().size();
      for (size_t pageNum = 0; pageNum < totalNumPages; pageNum++) {
        Page srcPage = srcBuf->getMultiPage()[pageNum].current().page;
        Page destPage = c_fm_->requestFreePage(
            srcBuf->pageSize(),
            false);  // may modify and use api "FileBuffer::addNewMultiPage" instead
        MultiPage multiPage(srcBuf->pageSize());
        multiPage.push(destPage, converted_data_epoch);
        destBuf->multiPages_.push_back(multiPage);
        size_t reservedHeaderSize = srcBuf->reservedHeaderSize();
        copyPage(srcPage, c_fm_, destPage, reservedHeaderSize, srcBuf->pageDataSize(), 0);
        destBuf->writeHeader(destPage, pageNum, converted_data_epoch, false);
      }
    }
    nextFileId_ = maxFileId + 1;
  } else {
    readOnlyCheck("create file", path.string());
    if (!boost::filesystem::create_directory(path)) {
      LOG(FATAL) << "Specified path does not exist: " << path;
    }
  }
  isFullyInitted_ = true;
}

void FileMgr::closePhysicalUnlocked() {
  for (const auto& [idx, file_info] : files_) {
    if (file_info.use_count() > 1) {
      // Retained by a detached buffer; its file is closed when the last
      // reference is released.
      continue;
    }
    if (file_info->f) {
      close(file_info->f);
      file_info->f = nullptr;
    }
  }

  if (DBMetaFile_) {
    close(DBMetaFile_);
    DBMetaFile_ = nullptr;
  }

  if (epochFile_) {
    close(epochFile_);
    epochFile_ = nullptr;
  }
}

void FileMgr::closeRemovePhysical() {
  auto path = getFileMgrBasePath();
  readOnlyCheck("rename file", path);

  {
    // Detach pinned buffers before closing files: their retained FileInfo
    // handles keep the files they need open past the rename. Lock order is
    // chunk index before files (same as deleteBufferUnlocked). pin_mutex_ is
    // try-locked while the index lock is held; busy buffers are retried after
    // the index lock is dropped so their pin holders can finish.
    bool warned = false;
    while (true) {
      bool all_detached = true;
      {
        heavyai::unique_lock<heavyai::TrackedSharedMutex> chunk_index_write_lock(
            chunkIndexMutex_);
        if (!warned) {
          for (const auto& [key, buffer] : chunkIndex_) {
            if (buffer->getPinCount() > 0) {
              // A leaked pin blocks eviction, rolloff, and sidecar conversion of its
              // buffer for as long as it lives — surface it loudly.
              LOG(WARNING) << "FileMgr closing with pinned buffer (leaked pin): "
                           << show_chunk(key);
            }
          }
          warned = true;
        }
        heavyai::shared_lock<heavyai::shared_mutex> files_read_lock(files_rw_mutex_);
        for (auto it = chunkIndex_.begin(); it != chunkIndex_.end();) {
          auto* buffer = it->second;
          auto pin_lock = buffer->tryLockPinMutex();
          if (!pin_lock.owns_lock()) {
            all_detached = false;
            ++it;
            continue;
          }
          auto [db_id, tb_id] = get_table_prefix(it->first);
          if (buffer->detachForDelete(
                  files_, num_reader_threads_, epoch(db_id, tb_id), false)) {
            it = chunkIndex_.erase(it);
          } else {
            ++it;
          }
        }
      }
      if (all_detached) {
        break;
      }
      std::this_thread::yield();
    }
  }

  {
    heavyai::unique_lock<heavyai::shared_mutex> write_lock(files_rw_mutex_);
    closePhysicalUnlocked();
  }
  /* rename for later deletion the directory containing table related data */
  File_Namespace::renameForDelete(path);
}

// TODO(Misiu): This function is almost identical to FileInfo::copyPage.  Deduplicate.
void FileMgr::copyPage(Page& srcPage,
                       FileMgr* destFileMgr,
                       Page& destPage,
                       const size_t reservedHeaderSize,
                       const size_t numBytes,
                       const size_t offset) {
  CHECK(offset + numBytes <= page_size_);
  FileInfo* srcFileInfo = getFileInfoForFileId(srcPage.fileId);
  FileInfo* destFileInfo = destFileMgr->getFileInfoForFileId(destPage.fileId);
  int8_t* buffer = reinterpret_cast<int8_t*>(checked_malloc(numBytes));
  ScopeGuard guard = [&buffer] { ::free(buffer); };

  size_t bytesRead = srcFileInfo->read(
      srcPage.pageNum * page_size_ + offset + reservedHeaderSize, numBytes, buffer);
  CHECK(bytesRead == numBytes);
  size_t bytesWritten = destFileInfo->write(
      destPage.pageNum * page_size_ + offset + reservedHeaderSize, numBytes, buffer);
  CHECK(bytesWritten == numBytes);
}

void FileMgr::createEpochFile(const std::string& epochFileName) {
  std::string epochFilePath(fileMgrBasePath_ + "/" + epochFileName);
  readOnlyCheck("create file", epochFilePath);
  if (boost::filesystem::exists(epochFilePath)) {
    LOG(FATAL) << "Epoch file '" << epochFilePath << "' already exists";
  }
  epochFile_ = create(epochFilePath, sizeof(Epoch::byte_size()));
  // Write out current epoch to file - which if this
  // function is being called should be 0
  writeAndSyncEpochToDisk();
}

int32_t FileMgr::openAndReadLegacyEpochFile(const std::string& epochFileName) {
  std::string epochFilePath(fileMgrBasePath_ + "/" + epochFileName);
  if (!boost::filesystem::exists(epochFilePath)) {
    return 0;
  }

  if (!boost::filesystem::is_regular_file(epochFilePath)) {
    LOG(FATAL) << "Epoch file `" << epochFilePath << "` is not a regular file";
  }
  if (boost::filesystem::file_size(epochFilePath) < 4) {
    LOG(FATAL) << "Epoch file `" << epochFilePath
               << "` is not sized properly (current size: "
               << boost::filesystem::file_size(epochFilePath) << ", expected size: 4)";
  }
  FILE* legacyEpochFile = open(epochFilePath);
  int32_t epoch;
  read(legacyEpochFile, 0, sizeof(int32_t), (int8_t*)&epoch, epochFilePath);
  close(legacyEpochFile);
  return epoch;
}

void FileMgr::openAndReadEpochFile(const std::string& epochFileName) {
  if (!epochFile_) {  // Check to see if already open
    std::string epochFilePath(fileMgrBasePath_ + "/" + epochFileName);
    if (!boost::filesystem::exists(epochFilePath)) {
      LOG(FATAL) << "Epoch file `" << epochFilePath << "` does not exist";
    }
    if (!boost::filesystem::is_regular_file(epochFilePath)) {
      LOG(FATAL) << "Epoch file `" << epochFilePath << "` is not a regular file";
    }
    if (boost::filesystem::file_size(epochFilePath) != Epoch::byte_size()) {
      LOG(FATAL) << "Epoch file `" << epochFilePath
                 << "` is not sized properly (current size: "
                 << boost::filesystem::file_size(epochFilePath)
                 << ", expected size: " << Epoch::byte_size() << ")";
    }
    epochFile_ = open(epochFilePath);
  }
  read(epochFile_, 0, Epoch::byte_size(), epoch_.storage_ptr(), epochFileName);
}

void FileMgr::writeAndSyncEpochToDisk() {
  CHECK(epochFile_);
  writeFile(epochFile_, 0, Epoch::byte_size(), epoch_.storage_ptr());
  int32_t status = fflush(epochFile_);
  CHECK(status == 0) << "Could not flush epoch file to disk";
  status = heavyai::fsync(fileno(epochFile_));
  CHECK(status == 0) << "Could not sync epoch file to disk";
  epochIsCheckpointed_ = true;
}

void FileMgr::freePagesBeforeEpoch(const int32_t min_epoch) {
  heavyai::shared_lock<heavyai::TrackedSharedMutex> chunk_index_read_lock(chunkIndexMutex_);
  freePagesBeforeEpochUnlocked(min_epoch, chunkIndex_.begin(), chunkIndex_.end());
}

void FileMgr::freePagesBeforeEpochUnlocked(
    const int32_t min_epoch,
    const ChunkKeyToChunkMap::iterator lower_bound,
    const ChunkKeyToChunkMap::iterator upper_bound) {
  for (auto chunkIt = lower_bound; chunkIt != upper_bound; ++chunkIt) {
    // The index lock is held (read or write mode), so pin_mutex_ can only be
    // try-acquired. A busy buffer is skipped — rolloff is a watermark and the
    // next checkpoint reclaims its old pages.
    auto pin_lock = chunkIt->second->tryLockPinMutex();
    if (pin_lock.owns_lock()) {
      chunkIt->second->freePagesBeforeEpoch(min_epoch);
    }
  }
}

void FileMgr::rollOffOldData(const int32_t epoch_ceiling, const bool should_checkpoint) {
  if (maxRollbackEpochs_ >= 0) {
    auto min_epoch = std::max(epoch_ceiling - maxRollbackEpochs_, epoch_.floor());
    if (min_epoch > epoch_.floor()) {
      freePagesBeforeEpoch(min_epoch);
      epoch_.floor(min_epoch);
      if (should_checkpoint) {
        checkpoint();
      }
    }
  }
}

std::string FileMgr::describeSelf() const {
  stringstream ss;
  ss << "table (" << fileMgrKey_.first << ", " << fileMgrKey_.second << ")";
  return ss.str();
}

void FileMgr::checkpoint() {
  checkpointMetadata(std::nullopt);
}

void FileMgr::checkMetadataWritable() const {
  if ((g_read_only || g_multi_instance) &&
      (fileMgrVersion_ == SIDECAR_METADATA_FILE_MGR_VERSION ||
       table_metadata_policy_.load() == TableMetadataPolicy::SidecarOnly)) {
    throw std::runtime_error(
        "Sidecar-only metadata writes require writable single-instance mode.");
  }
}

void FileMgr::validateNewMetadata(TableMetadataPolicy policy, int32_t retention) {
  if (policy == TableMetadataPolicy::SidecarOnly) {
    if (g_read_only || g_multi_instance || retention != 0 ||
        !g_enable_file_buffer_metadata_sidecar_only) {
      throw std::runtime_error(
          "SIDECAR_ONLY requires writable single-instance mode, MAX_ROLLBACK_EPOCHS=0 "
          "and --enable-file-buffer-metadata-sidecar-only=true for new chunks.");
    }
  }
}

void FileMgr::preflightMetadataRewrite(TableMetadataPolicy target) const {
  if (g_read_only || g_multi_instance || !hasFileMgrKey()) {
    throw std::runtime_error(
        "Storage metadata rewrite requires writable single-instance native storage.");
  }
  validateNewMetadata(target, maxRollbackEpochs());
  if (target == TableMetadataPolicy::SidecarCache &&
      !advisoryManifestEnabled(AdvisoryManifest::FileBufferMetadata)) {
    throw std::runtime_error(
        "SIDECAR_CACHE rewrite requires --enable-file-mgr-manifests=true.");
  }
  const bool only = target == TableMetadataPolicy::SidecarOnly;
  if (!only && hasGdeflateStorageForRollback()) {
    throw std::runtime_error(
        "Cannot use physical metadata pages with stored or pending GDeflate. Set "
        "STORAGE_COMPRESSION='NONE' and OPTIMIZE with STORAGE_COMPRESSION='CURRENT' "
        "first.");
  }
  {
    heavyai::shared_lock<heavyai::shared_mutex> lock(mutex_free_page_);
    if (!free_pages_.empty()) {
      throw std::runtime_error(
          "Checkpoint pending page changes before rewriting table metadata.");
    }
  }
  heavyai::shared_lock<heavyai::TrackedSharedMutex> lock(chunkIndexMutex_);
  for (const auto& [key, buf] : chunkIndex_) {
    if (buf->isDirty() || buf->pendingStorageCompressionConfig_ ||
        buf->initial_storage_compression_ || buf->initial_sidecar_metadata_ ||
        (!buf->usesMetadataSidecarOnly() && !buf->numMetadataPages())) {
      throw std::runtime_error(
          "Checkpoint pending chunk changes before rewriting table metadata.");
    }
    if (only && buf->hasDataPages()) {
      if (buf->serializeMetadataPayload().size() > MAX_SIDECAR_METADATA_PAYLOAD_SIZE) {
        throw std::runtime_error("Stored metadata exceeds the sidecar record limit for " +
                                 show_chunk(key));
      }
    } else {
      const auto header = buf->reservedHeaderSize_;
      if (header > buf->metadataPageSize_ ||
          buf->serializeMetadataPayload().size() > buf->metadataPageSize_ - header) {
        throw std::runtime_error(
            "Stored metadata does not fit in the physical metadata page for " +
            show_chunk(key) +
            ". Rewrite the payload with STORAGE_COMPRESSION='NONE' "
            "before converting its metadata to pages.");
      }
    }
  }
}

void FileMgr::checkpointMetadata(std::optional<TableMetadataPolicy> target) {
  std::lock_guard<std::mutex> lock(checkpoint_mutex_);
  checkMetadataWritable();
  if (target) {
    preflightMetadataRewrite(*target);
  }
  try {
    checkpointMetadataImpl(target);
  } catch (const std::exception& e) {
    if (target) {
      throw TableMetadataRewriteError(e.what());
    }
    throw;
  }
}

void FileMgr::checkpointMetadataImpl(std::optional<TableMetadataPolicy> target) {
  // Serializes whole checkpointMetadataImpl calls: writeDirtyBuffers no longer
  // holds the index lock across metadata writes, so without this two racing
  // checkpoints could write the same buffer's metadata twice at a shared epoch.
  std::lock_guard<std::mutex> checkpoint_lock(checkpoint_mutex_);
  VLOG(2) << "Checkpointing " << describeSelf() << " epoch: " << epoch();
  // Never replace a pending manifest that is still the only durable record of
  // the preceding committed epoch.
  if (must_publish_committed_metadata_) {
    if (!publishPendingFileBufferMetadataManifest()) {
      throw std::runtime_error(
          "Cannot publish committed sidecar metadata before checkpoint.");
    }
    must_publish_committed_metadata_ = false;
  }
  const bool writes_gdeflate = writeDirtyBuffers(target);
  const bool sidecar_table = fileMgrVersion_ == SIDECAR_METADATA_FILE_MGR_VERSION;
  if (writes_gdeflate) {
    checkpoint_has_gdeflate_.store(true);
  }
  rollOffOldData(epoch(), false /* shouldCheckpoint */);
  syncFilesToDisk();
  const bool needs_sidecar = sidecar_table && hasSidecarOnlyFileBufferMetadata();
  const bool metadata_manifest_prepared =
      (needs_sidecar || advisoryManifestEnabled(AdvisoryManifest::FileBufferMetadata)) &&
      writePendingFileBufferMetadataManifest(
          epoch(),
          needs_sidecar ? SIDECAR_METADATA_FILE_MGR_VERSION : DEFAULT_FILE_MGR_VERSION);
  if (needs_sidecar && !metadata_manifest_prepared) {
    throw std::runtime_error(
        "Could not durably prepare sidecar-only FileBuffer metadata for checkpoint");
  }
  writeAndSyncEpochToDisk();
  incrementEpoch();
  if (metadata_manifest_prepared) {
    must_publish_committed_metadata_ = needs_sidecar;
    if (publishPendingFileBufferMetadataManifest()) {
      must_publish_committed_metadata_ = false;
    } else if (needs_sidecar) {
      throw std::runtime_error("Committed sidecar metadata is pending publication.");
    }
  }
  freePages();
  if (sidecar_table && !needs_sidecar) {
    setFileMgrVersion(DEFAULT_FILE_MGR_VERSION);
  }
  // Clear the old image's restriction only after the replacement checkpoint succeeds.
  if (!writes_gdeflate) {
    checkpoint_has_gdeflate_.store(false);
  }
}

FileBuffer* FileMgr::createBuffer(const ChunkKey& key,
                                  const size_t page_size,
                                  const size_t num_bytes) {
  heavyai::unique_lock<heavyai::TrackedSharedMutex> chunkIndexWriteLock(chunkIndexMutex_);
  CHECK(chunkIndex_.find(key) == chunkIndex_.end())
      << "Chunk already exists: " + show_chunk(key);
  return createBufferUnlocked(key, page_size, num_bytes);
}

NativeStorageCompressionConfig FileMgr::storageCompressionForNewChunk(
    const std::string& codec,
    const int32_t max_rollback_epochs,
    const TableMetadataPolicy metadata_policy) {
  auto config = table_storage_compression_config(codec);
  if (config.codec == "gdeflate" &&
      (max_rollback_epochs != 0 || metadata_policy != TableMetadataPolicy::SidecarOnly)) {
    throw std::runtime_error(
        "Native GDeflate storage requires SIDECAR_ONLY and zero rollback epochs.");
  }
  return config;
}

// Assumes checks for a pre-existing key have already occurred.
FileBuffer* FileMgr::createBufferUnlocked(const ChunkKey& key,
                                          const size_t page_size,
                                          const size_t num_bytes) {
  std::unique_ptr<NativeStorageCompressionConfig> config;
  checkMetadataWritable();
  const auto policy = table_metadata_policy_.load();
  validateNewMetadata(policy, maxRollbackEpochs());
  if (auto codec = std::atomic_load(&table_storage_codec_)) {
    config = std::make_unique<NativeStorageCompressionConfig>(
        storageCompressionForNewChunk(*codec, maxRollbackEpochs(), policy));
    if (config->codec == "gdeflate") {
      may_have_gdeflate_.store(true);
    }
  }
  // Reject an unavailable table writer before publishing the key or reserving pages.
  std::unique_ptr<FileBuffer> buf(
      allocateBuffer(page_size ? page_size : page_size_, key, num_bytes));
  buf->initial_storage_compression_ = std::move(config);
  buf->initial_sidecar_metadata_ = policy == TableMetadataPolicy::SidecarOnly;
  CHECK(chunkIndex_.emplace(key, buf.get()).second);
  return buf.release();
}

FileBuffer* FileMgr::createBufferFromHeaders(
    const ChunkKey& key,
    const std::vector<HeaderInfo>::const_iterator& headerStartIt,
    const std::vector<HeaderInfo>::const_iterator& headerEndIt,
    const std::vector<int8_t>* metadataPayload) {
  heavyai::unique_lock<heavyai::TrackedSharedMutex> chunkIndexWriteLock(chunkIndexMutex_);
  CHECK(chunkIndex_.find(key) == chunkIndex_.end())
      << "Chunk already exists for key: " << show_chunk(key);
  std::unique_ptr<FileBuffer> buf(
      allocateBuffer(key, headerStartIt, headerEndIt, metadataPayload));
  CHECK(chunkIndex_.emplace(key, buf.get()).second);
  if (buf->isGdeflateStorageCompressed()) {
    may_have_gdeflate_.store(true);
    checkpoint_has_gdeflate_.store(true);
  }
  return buf.release();
}

bool FileMgr::isBufferOnDevice(const ChunkKey& key) {
  heavyai::shared_lock<heavyai::TrackedSharedMutex> chunkIndexReadLock(chunkIndexMutex_);
  return chunkIndex_.find(key) != chunkIndex_.end();
}

std::vector<ChunkKey> FileMgr::getPinnedBufferKeys() const {
  heavyai::shared_lock<heavyai::TrackedSharedMutex> chunk_index_read_lock(
      chunkIndexMutex_);
  std::vector<ChunkKey> pinned_keys;
  for (const auto& [key, buffer] : chunkIndex_) {
    if (buffer->getPinCount() > 0) {
      pinned_keys.push_back(key);
    }
  }
  return pinned_keys;
}

void FileMgr::deleteBuffer(const ChunkKey& key, const bool purge) {
  while (true) {
    {
      heavyai::unique_lock<heavyai::TrackedSharedMutex> chunkIndexWriteLock(
          chunkIndexMutex_);
      if (purge) {
        checkMetadataWritable();
      }
      auto chunk_it = chunkIndex_.find(key);
      CHECK(chunk_it != chunkIndex_.end())
          << "Chunk does not exist: " << show_chunk(key);
      if (auto erased_it = deleteBufferUnlocked(chunk_it, purge)) {
        return;
      }
    }
    // The buffer's pin scope was busy: release the index lock before retrying
    // so the pin holder — which may be waiting on the index — can finish.
    std::this_thread::yield();
  }
}

std::optional<ChunkKeyToChunkMap::iterator> FileMgr::deleteBufferUnlocked(
    const ChunkKeyToChunkMap::iterator chunk_it,
    const bool purge) {
  auto* buffer = chunk_it->second;
  // pin_mutex_ is try-locked because the index lock is held by the caller: a
  // blocking acquire would invert the pin -> index order used by
  // requestFreePage's callers. nullopt means busy — retry or skip.
  auto pin_lock = buffer->tryLockPinMutex();
  if (!pin_lock.owns_lock()) {
    return std::nullopt;
  }
  auto [db_id, tb_id] = get_table_prefix(chunk_it->first);
  // Reads the file map under a shared files lock: detachForDelete snapshots shared
  // FileInfo handles out of it while createFileInfo may be mutating it elsewhere.
  heavyai::shared_lock<heavyai::shared_mutex> files_read_lock(files_rw_mutex_);
  const bool detached =
      buffer->detachForDelete(files_, num_reader_threads_, epoch(db_id, tb_id), purge);
  // Pinned or not, drop the index entry now so a recreated key resolves to a
  // fresh buffer; a detached buffer frees itself on its last unPin.
  auto erased_it = chunkIndex_.erase(chunk_it);
  if (!detached) {
    // The entry is gone, so no index path can reach the buffer; release the
    // pin scope before deleting so pin_lock's destructor never unlocks a dead
    // mutex.
    pin_lock.unlock();
    if (purge) {
      buffer->freePages();
    }
    delete buffer;
  }
  return erased_it;
}

void FileMgr::deleteBuffersWithPrefix(const ChunkKey& keyPrefix, const bool purge) {
  // Keys whose buffer pin scope was busy are collected and retried after
  // releasing the index lock — blocking on pin_mutex_ under the index would
  // invert the pin -> index order.
  std::vector<ChunkKey> busy_keys;
  {
    heavyai::unique_lock<heavyai::TrackedSharedMutex> chunkIndexWriteLock(
        chunkIndexMutex_);
    if (purge) {
      checkMetadataWritable();
    }
    auto chunkIt = chunkIndex_.lower_bound(keyPrefix);
    if (chunkIt == chunkIndex_.end()) {
      return;  // should we throw?
    }
    while (chunkIt != chunkIndex_.end() &&
           std::search(chunkIt->first.begin(),
                       chunkIt->first.begin() + keyPrefix.size(),
                       keyPrefix.begin(),
                       keyPrefix.end()) != chunkIt->first.begin() + keyPrefix.size()) {
      if (auto erased_it = deleteBufferUnlocked(chunkIt, purge)) {
        chunkIt = *erased_it;
      } else {
        busy_keys.push_back(chunkIt->first);
        ++chunkIt;
      }
    }
  }
  while (!busy_keys.empty()) {
    std::this_thread::yield();
    heavyai::unique_lock<heavyai::TrackedSharedMutex> chunkIndexWriteLock(
        chunkIndexMutex_);
    for (auto key_it = busy_keys.begin(); key_it != busy_keys.end();) {
      auto chunk_it = chunkIndex_.find(*key_it);
      if (chunk_it == chunkIndex_.end() || deleteBufferUnlocked(chunk_it, purge)) {
        key_it = busy_keys.erase(key_it);
      } else {
        ++key_it;
      }
    }
  }
}

FileBuffer* FileMgr::getBuffer(const ChunkKey& key, const size_t num_bytes) {
  heavyai::shared_lock<heavyai::TrackedSharedMutex> chunk_index_read_lock(chunkIndexMutex_);
  auto* buffer = getBufferUnlocked(key, num_bytes);
  buffer->pin();
  return buffer;
}

FileBuffer* FileMgr::getBufferUnlocked(const ChunkKey& key,
                                       const size_t num_bytes) const {
  auto chunk_it = chunkIndex_.find(key);
  CHECK(chunk_it != chunkIndex_.end()) << "Chunk does not exist: " << show_chunk(key);
  return chunk_it->second;
}

void FileMgr::fetchBuffer(const ChunkKey& key,
                          AbstractBuffer* destBuffer,
                          const size_t numBytes) {
  // reads chunk specified by ChunkKey into AbstractBuffer provided by
  // destBuffer
  CHECK(!destBuffer->isDirty())
      << "Aborting attempt to fetch a chunk marked dirty. Chunk inconsistency for key: "
      << show_chunk(key);
  AbstractBuffer* chunk = getBuffer(key);
  // chunk's size is either specified in function call with numBytes or we
  // just look at pageSize * numPages in FileBuffer
  if (numBytes > 0 && numBytes > chunk->size()) {
    LOG(FATAL) << "Chunk retrieved for key `" << show_chunk(key) << "` is smaller ("
               << chunk->size() << ") than number of bytes requested (" << numBytes
               << ")";
  }
  chunk->copyTo(destBuffer, numBytes);
  chunk->unPin();
}

FileBuffer* FileMgr::putBuffer(const ChunkKey& key,
                               AbstractBuffer* srcBuffer,
                               const size_t numBytes) {
  auto chunk = getOrCreateBuffer(key);
  chunk->checkInitialStorageWriteAllowed();
  const size_t oldChunkSize = chunk->size();
  const bool oldChunkDirty = chunk->isDirty();
  const bool oldChunkAppended = chunk->isAppended();
  const bool oldChunkUpdated = chunk->isUpdated();
  const auto oldChunkSqlType = chunk->getSqlType();
  const bool atomicPhysicalRewrite =
      chunk->isStorageCompressed() || chunk->initial_storage_compression_;
  std::optional<ChunkMetadata> oldChunkMetadata;
  if (atomicPhysicalRewrite && chunk->hasEncoder()) {
    oldChunkMetadata = chunk->getEncoder()->getMetadata();
  }
  const auto restoreChunkMetadata = [&] {
    if (oldChunkMetadata) {
      chunk->setMetadata(*oldChunkMetadata);
    } else {
      chunk->resetToEmpty();
      chunk->setSqlType(oldChunkSqlType);
      chunk->setSize(oldChunkSize);
    }
    chunk->clearDirtyBits();
    if (oldChunkUpdated) {
      chunk->setUpdated();
    }
    if (oldChunkAppended) {
      chunk->setAppended();
    }
    if (oldChunkDirty && !oldChunkUpdated && !oldChunkAppended) {
      chunk->setDirty();
    }
  };
  // write the buffer's data to the Chunk
  const size_t newChunkSize = (numBytes == 0) ? srcBuffer->size() : numBytes;
  if (chunk->isDirty()) {
    // multiple appends are allowed,
    // but only single update is allowed
    if (srcBuffer->isUpdated() && chunk->isUpdated()) {
      LOG(FATAL) << "Aborting attempt to write a chunk marked dirty. Chunk inconsistency "
                    "for key: "
                 << show_chunk(key);
    }
  }
  CHECK(srcBuffer->isDirty()) << "putBuffer expects a dirty buffer";
  try {
    if (atomicPhysicalRewrite) {
      chunk->syncEncoder(srcBuffer);
    }
    if (srcBuffer->isUpdated()) {
      // chunk size is not changed when fixed rows are updated or are marked as deleted.
      // but when rows are vacuumed or varlen rows are updated (new rows are appended),
      // chunk size will change. For vacuum, checkpoint should sync size from cpu to disk.
      // For varlen update, it takes another route via fragmenter using disk-level buffer.
      const bool full_update = !numBytes && !chunk->isDirty();
      if (full_update && chunk->isStorageCompressed() && newChunkSize != oldChunkSize) {
        // The source is the complete replacement. Do not resize and then decode the
        // old frames: their lengths describe the old logical image.
        CHECK(srcBuffer->getType() == CPU_LEVEL);
        chunk->replacePhysicalPayload(srcBuffer->getMemoryPtr(),
                                      newChunkSize,
                                      chunk->getFileMgrEpoch(),
                                      chunk->currentStorageCompressionConfig());
        chunk->setUpdated();
      } else {
        if (full_update && !chunk->initial_storage_compression_) {
          chunk->setSize(newChunkSize);
        }
        chunk->write(srcBuffer->getMemoryPtr(),
                     newChunkSize,
                     0,
                     srcBuffer->getType(),
                     srcBuffer->getDeviceId());
      }
    } else if (srcBuffer->isAppended()) {
      CHECK_LT(oldChunkSize, newChunkSize);
      chunk->append((int8_t*)srcBuffer->getMemoryPtr() + oldChunkSize,
                    newChunkSize - oldChunkSize,
                    srcBuffer->getType(),
                    srcBuffer->getDeviceId());
    } else {
      // If dirty buffer comes in unmarked, it must be empty.
      // Encoder sync is still required to flush the metadata.
      CHECK(numBytes == 0)
          << "Dirty buffer with size > 0 must be marked as isAppended() or isUpdated()";
    }
  } catch (...) {
    // Compressed payload replacement retains the complete old physical image until the
    // replacement succeeds. Keep its encoder metadata and dirty state paired with that
    // image if compression, allocation, or I/O fails.
    if (atomicPhysicalRewrite) {
      restoreChunkMetadata();
    }
    throw;
  }
  // chunk->clearDirtyBits(); // Hack: because write and append will set dirty bits
  //@todo commenting out line above will make sure this metadata is set
  // but will trigger error on fetch chunk
  if (!atomicPhysicalRewrite) {
    chunk->syncEncoder(srcBuffer);
  }
  srcBuffer->clearDirtyBits();
  return chunk;
}

AbstractBuffer* FileMgr::alloc(const size_t numBytes = 0) {
  LOG(FATAL) << "Operation not supported";
  return nullptr;  // satisfy return-type warning
}

void FileMgr::free(AbstractBuffer* buffer) {
  LOG(FATAL) << "Operation not supported";
}

Page FileMgr::requestFreePage(size_t pageSize, const bool isMetadata) {
  std::lock_guard<std::mutex> lock(getPageMutex_);

  auto candidateFiles = fileIndex_.equal_range(pageSize);
  int32_t pageNum = -1;
  for (auto fileIt = candidateFiles.first; fileIt != candidateFiles.second; ++fileIt) {
    FileInfo* fileInfo = getFileInfoForFileId(fileIt->second);
    pageNum = fileInfo->getFreePage();
    if (pageNum != -1) {
      return (Page(fileInfo->fileId, pageNum));
    }
  }
  // if here then we need to add a file
  FileInfo* fileInfo;
  if (isMetadata) {
    fileInfo = createFileInfo(pageSize, num_pages_per_metadata_file_);
  } else {
    fileInfo = createFileInfo(pageSize, num_pages_per_data_file_);
  }
  pageNum = fileInfo->getFreePage();
  CHECK(pageNum != -1);
  return (Page(fileInfo->fileId, pageNum));
}

void FileMgr::requestFreePages(size_t numPagesRequested,
                               size_t pageSize,
                               std::vector<Page>& pages,
                               const bool isMetadata) {
  // not used currently
  // @todo add method to FileInfo to get more than one page
  std::lock_guard<std::mutex> lock(getPageMutex_);
  auto candidateFiles = fileIndex_.equal_range(pageSize);
  size_t numPagesNeeded = numPagesRequested;
  for (auto fileIt = candidateFiles.first; fileIt != candidateFiles.second; ++fileIt) {
    FileInfo* fileInfo = getFileInfoForFileId(fileIt->second);
    int32_t pageNum;
    do {
      pageNum = fileInfo->getFreePage();
      if (pageNum != -1) {
        pages.emplace_back(fileInfo->fileId, pageNum);
        numPagesNeeded--;
      }
    } while (pageNum != -1 && numPagesNeeded > 0);
    if (numPagesNeeded == 0) {
      break;
    }
  }
  while (numPagesNeeded > 0) {
    FileInfo* fileInfo;
    if (isMetadata) {
      fileInfo = createFileInfo(pageSize, num_pages_per_metadata_file_);
    } else {
      fileInfo = createFileInfo(pageSize, num_pages_per_data_file_);
    }
    int32_t pageNum;
    do {
      pageNum = fileInfo->getFreePage();
      if (pageNum != -1) {
        pages.emplace_back(fileInfo->fileId, pageNum);
        numPagesNeeded--;
      }
    } while (pageNum != -1 && numPagesNeeded > 0);
    if (numPagesNeeded == 0) {
      break;
    }
  }
  CHECK(pages.size() == numPagesRequested);
}

FileInfo* FileMgr::openExistingFile(const std::string& path,
                                    const int fileId,
                                    const size_t pageSize,
                                    const size_t numPages,
                                    std::vector<HeaderInfo>& headerVec) {
  FILE* f = open(path);
  auto file_info = std::make_shared<FileInfo>(this,
                                              fileId,
                                              f,
                                              pageSize,
                                              numPages,
                                              path,
                                              false);  // false means don't init file

  file_info->openExistingFile(headerVec);
  heavyai::unique_lock<heavyai::shared_mutex> write_lock(files_rw_mutex_);
  CHECK(files_.find(fileId) == files_.end()) << "Attempting to re-open file";
  files_.emplace(fileId, std::move(file_info));
  fileIndex_.insert(std::pair<size_t, int32_t>(pageSize, fileId));
  return getFileInfoForFileId(fileId);
}

FileInfo* FileMgr::createFileInfo(const size_t pageSize, const size_t numPages) {
  readOnlyCheck("create file",
                get_data_file_path(fileMgrBasePath_, nextFileId_, pageSize));
  // check arguments
  if (pageSize == 0 || numPages == 0) {
    LOG(FATAL) << "File creation failed: pageSize and numPages must be greater than 0.";
  }

  // create the new file
  auto [f, file_path] = create(fileMgrBasePath_,
                               nextFileId_,
                               pageSize,
                               numPages);  // TM: not sure if I like naming scheme here -
                                           // should be in separate namespace?
  CHECK(f);

  // instantiate a new FileInfo for the newly created file
  int32_t fileId = nextFileId_++;
  auto fInfo = std::make_shared<FileInfo>(this,
                                          fileId,
                                          f,
                                          pageSize,
                                          numPages,
                                          file_path,
                                          true);  // true means init file
  CHECK(fInfo);

  heavyai::unique_lock<heavyai::shared_mutex> write_lock(files_rw_mutex_);
  // update file manager data structures
  files_[fileId] = std::move(fInfo);
  fileIndex_.insert(std::pair<size_t, int32_t>(pageSize, fileId));

  return getFileInfoForFileId(fileId);
}

FILE* FileMgr::getFileForFileId(const int32_t fileId) {
  CHECK(fileId >= 0);
  CHECK(files_.find(fileId) != files_.end()) << "File does not exist for id: " << fileId;
  return files_.at(fileId)->f;
}

bool FileMgr::hasChunkMetadataForKeyPrefix(const ChunkKey& key_prefix) {
  heavyai::shared_lock<heavyai::TrackedSharedMutex> chunk_index_read_lock(chunkIndexMutex_);
  auto chunk_it = chunkIndex_.lower_bound(key_prefix);
  if (chunk_it == chunkIndex_.end()) {
    return false;
  } else {
    auto it_pair =
        std::mismatch(key_prefix.begin(), key_prefix.end(), chunk_it->first.begin());
    return it_pair.first == key_prefix.end();
  }
}

void FileMgr::getChunkMetadataVecForKeyPrefix(ChunkMetadataVector& chunkMetadataVec,
                                              const ChunkKey& keyPrefix) {
  heavyai::unique_lock<heavyai::TrackedSharedMutex> chunkIndexWriteLock(chunkIndexMutex_);
  auto chunkIt = chunkIndex_.lower_bound(keyPrefix);
  if (chunkIt == chunkIndex_.end()) {
    return;  // throw?
  }
  while (chunkIt != chunkIndex_.end() &&
         std::search(chunkIt->first.begin(),
                     chunkIt->first.begin() + keyPrefix.size(),
                     keyPrefix.begin(),
                     keyPrefix.end()) != chunkIt->first.begin() + keyPrefix.size()) {
    const auto& [key, buf] = *chunkIt;
    if (buf->hasEncoder()) {
      chunkMetadataVec.emplace_back(
          key, std::make_shared<ChunkMetadata>(buf->encoder_->getMetadata()));
    }
    chunkIt++;
  }
}

StorageRewriteStats FileMgr::rewriteStoragePayloadsWithPrefix(
    const ChunkKey& keyPrefix,
    const NativeStorageCompressionConfig& compression_config) {
  checkMetadataWritable();
  validate_native_storage_compression_config(compression_config);
  auto has_prefix = [](const ChunkKey& key, const ChunkKey& prefix) {
    return key.size() >= prefix.size() &&
           std::equal(prefix.begin(), prefix.end(), key.begin());
  };

  StorageRewriteStats total;
  heavyai::unique_lock<heavyai::TrackedSharedMutex> chunk_index_write_lock(chunkIndexMutex_);
  auto chunk_it = chunkIndex_.lower_bound(keyPrefix);
  if (compression_config.enabled &&
      boost::iequals(compression_config.codec, "gdeflate")) {
    if (table_metadata_policy_.load() != TableMetadataPolicy::SidecarOnly ||
        maxRollbackEpochs() != 0) {
      throw std::runtime_error(
          "GDeflate requires STORAGE_METADATA='SIDECAR_ONLY' and zero rollback epochs.");
    }
    for (auto it = chunk_it; it != chunkIndex_.end() && has_prefix(it->first, keyPrefix);
         ++it) {
      if (it->second->hasDataPages() && !it->second->usesMetadataSidecarOnly()) {
        throw std::runtime_error(
            "GDeflate requires sidecar-only metadata for existing data chunks. Run "
            "OPTIMIZE TABLE with STORAGE_METADATA='CURRENT' before rewriting payloads.");
      }
    }
  }
  while (chunk_it != chunkIndex_.end() && has_prefix(chunk_it->first, keyPrefix)) {
    const auto& [key, buf] = *chunk_it;
    if (buf->hasDataPages()) {
      const auto stats = buf->rewriteStoragePayload(epoch(), compression_config);
      total.chunks_seen += stats.chunks_seen;
      total.chunks_rewritten += stats.chunks_rewritten;
      total.chunks_already_compressed += stats.chunks_already_compressed;
      total.logical_bytes += stats.logical_bytes;
      total.old_physical_bytes += stats.old_physical_bytes;
      total.new_physical_bytes += stats.new_physical_bytes;
    }
    ++chunk_it;
  }
  return total;
}

size_t FileMgr::getNumUsedMetadataPagesForChunkKey(const ChunkKey& chunkKey) const {
  heavyai::shared_lock<heavyai::TrackedSharedMutex> read_lock(chunkIndexMutex_);
  const auto& chunkIt = chunkIndex_.find(chunkKey);
  if (chunkIt != chunkIndex_.end()) {
    return chunkIt->second->numMetadataPages();
  } else {
    throw std::runtime_error("Chunk was not found.");
  }
}

bool FileMgr::getDBConvert() const {
  return gfm_->getDBConvert();
}

void FileMgr::createOrMigrateTopLevelMetadata() {
  auto file_version = readVersionFromDisk(DB_META_FILENAME);
  auto gfm_version = gfm_->db_version_;

  if (file_version > gfm_version) {
    LOG(FATAL) << "DB forward compatibility is not supported. Version of HeavyDB "
                  "software used is older than the version of DB being read: "
               << file_version;
  }
  if (file_version == INVALID_VERSION || file_version < gfm_version) {
    // new system, or we are moving forward versions
    // system wide migration would go here if required
    writeAndSyncVersionToDisk(DB_META_FILENAME, gfm_version);
    return;
  }
}

int32_t FileMgr::readVersionFromDisk(const std::string& versionFileName) const {
  const std::string versionFilePath(fileMgrBasePath_ + "/" + versionFileName);
  if (!boost::filesystem::exists(versionFilePath) ||
      !boost::filesystem::is_regular_file(versionFilePath) ||
      boost::filesystem::file_size(versionFilePath) < 4) {
    return INVALID_VERSION;
  }
  FILE* versionFile = open(versionFilePath);
  int32_t version;
  read(versionFile, 0, sizeof(int32_t), (int8_t*)&version, versionFilePath);
  close(versionFile);
  return version;
}

void FileMgr::writeAndSyncVersionToDisk(const std::string& versionFileName,
                                        const int32_t version) {
  const std::string versionFilePath(fileMgrBasePath_ + "/" + versionFileName);
  readOnlyCheck("write file", versionFilePath);
  FILE* versionFile;
  if (boost::filesystem::exists(versionFilePath)) {
    int32_t oldVersion = readVersionFromDisk(versionFileName);
    LOG(INFO) << "Storage version file `" << versionFilePath
              << "` already exists, its current version is " << oldVersion;
    versionFile = open(versionFilePath);
  } else {
    versionFile = create(versionFilePath, sizeof(int32_t));
  }
  write(versionFile, 0, sizeof(int32_t), (int8_t*)&version);
  int32_t status = fflush(versionFile);
  if (status != 0) {
    LOG(FATAL) << "Could not flush version file " << versionFilePath << " to disk";
  }
  status = heavyai::fsync(fileno(versionFile));
  if (status != 0) {
    LOG(FATAL) << "Could not sync version file " << versionFilePath << " to disk";
  }
  close(versionFile);
}

void FileMgr::migrateEpochFileV0() {
  const std::string versionFilePath(fileMgrBasePath_ + "/" + FILE_MGR_VERSION_FILENAME);
  LOG(INFO) << "Migrating file format version from 0 to 1 for  `" << versionFilePath;
  readOnlyCheck("migrate epoch file", versionFilePath);
  epoch_.floor(Epoch::min_allowable_epoch());
  epoch_.ceiling(openAndReadLegacyEpochFile(LEGACY_EPOCH_FILENAME));
  createEpochFile(EPOCH_FILENAME);
  writeAndSyncEpochToDisk();
  int32_t migrationCompleteVersion = 1;
  writeAndSyncVersionToDisk(FILE_MGR_VERSION_FILENAME, migrationCompleteVersion);
}

void FileMgr::migrateLegacyFilesV1() {
  LOG(INFO) << "Migrating file format version from 1 to 2";
  readOnlyCheck("migrate file format version");
  renameAndSymlinkLegacyFiles(fileMgrBasePath_);
  constexpr int32_t migration_complete_version{2};
  writeAndSyncVersionToDisk(FILE_MGR_VERSION_FILENAME, migration_complete_version);
}

void FileMgr::renameAndSymlinkLegacyFiles(const std::string& table_data_dir) {
  std::map<boost::filesystem::path, boost::filesystem::path> old_to_new_paths;
  for (boost::filesystem::directory_iterator it(table_data_dir), end_it; it != end_it;
       it++) {
    const auto old_path = boost::filesystem::canonical(it->path());
    if (boost::filesystem::is_regular_file(it->status()) &&
        old_path.extension().string() == kLegacyDataFileExtension) {
      auto new_path = old_path;
      new_path.replace_extension(DATA_FILE_EXT);
      old_to_new_paths[old_path] = new_path;
    }
  }
  for (const auto& [old_path, new_path] : old_to_new_paths) {
    boost::filesystem::rename(old_path, new_path);
    LOG(INFO) << "Rebrand migration: Renamed " << old_path << " to " << new_path;
    boost::filesystem::create_symlink(new_path.filename(), old_path);
    LOG(INFO) << "Rebrand migration: Added symlink from " << old_path << " to "
              << new_path.filename();
  }
}

void FileMgr::migrateToLatestFileMgrVersion() {
  fileMgrVersion_ = readVersionFromDisk(FILE_MGR_VERSION_FILENAME);
  if (fileMgrVersion_ == INVALID_VERSION) {
    fileMgrVersion_ = 0;
    writeAndSyncVersionToDisk(FILE_MGR_VERSION_FILENAME, fileMgrVersion_);
  } else if (fileMgrVersion_ > LATEST_FILE_MGR_VERSION) {
    LOG(FATAL)
        << "Table storage forward compatibility is not supported. Version of HeavyDB "
           "software used is older than the version of table being read: "
        << fileMgrVersion_;
  }

  while (fileMgrVersion_ < DEFAULT_FILE_MGR_VERSION) {
    switch (fileMgrVersion_) {
      case 0: {
        migrateEpochFileV0();
        break;
      }
      case 1: {
        migrateLegacyFilesV1();
        break;
      }
      default: {
        UNREACHABLE();
      }
    }
    fileMgrVersion_++;
  }
}

/*
 * @brief sets the epoch to a user-specified value
 *
 * With the introduction of optional capped history on files, the possibility of
 * multiple successive rollbacks to earlier epochs means that we cannot rely on
 * the maxRollbackEpochs_ variable alone (initialized from a value stored in Catalog) to
 * guarantee that we can set an epoch at any given value. This function checks the
 * user-specified epoch value to ensure it is both not higher than the last checkpointed
 * epoch AND it is >= the epoch floor, which on an uncapped value will be the epoch the
 * table table was created at (default 0), and for capped tables, the lowest epoch for
 * which we have complete data, now materialized in the epoch metadata itself. */

void FileMgr::setEpoch(const int32_t newEpoch) {
  if (newEpoch < epoch_.floor()) {
    std::stringstream error_message;
    error_message << "Cannot set epoch for " << describeSelf()
                  << " lower than the minimum rollback epoch (" << epoch_.floor() << ").";
    throw std::runtime_error(error_message.str());
  }
  epoch_.ceiling(newEpoch);
  writeAndSyncEpochToDisk();
}

void FileMgr::free_page(std::pair<FileInfo*, int32_t>&& page) {
  std::unique_lock<heavyai::shared_mutex> lock(mutex_free_page_);
  free_pages_.push_back(page);
}

void FileMgr::removeTableRelatedDS(const int32_t db_id, const int32_t table_id) {
  UNREACHABLE();
}

/**
 * Resumes an interrupted file compaction process. This method would
 * normally only be called when re-initializing the file manager
 * after a crash occurred in the middle of file compaction.
 */
void FileMgr::resumeFileCompaction(const std::string& status_file_name) {
  readOnlyCheck("resume file compaction", status_file_name);

  if (status_file_name == COPY_PAGES_STATUS) {
    // Delete status file and restart data compaction process
    auto file_path = getFilePath(status_file_name);
    CHECK(boost::filesystem::exists(file_path));
    boost::filesystem::remove(file_path);
    compactFiles();
  } else if (status_file_name == UPDATE_PAGE_VISIBILITY_STATUS) {
    // Execute second and third phases of data compaction
    heavyai::unique_lock<heavyai::shared_mutex> write_lock(files_rw_mutex_);
    auto page_mappings = readPageMappingsFromStatusFile();
    updateMappedPagesVisibility(page_mappings);
    renameCompactionStatusFile(UPDATE_PAGE_VISIBILITY_STATUS, DELETE_EMPTY_FILES_STATUS);
    deleteEmptyFiles();
  } else if (status_file_name == DELETE_EMPTY_FILES_STATUS) {
    // Execute last phase of data compaction
    heavyai::unique_lock<heavyai::shared_mutex> write_lock(files_rw_mutex_);
    deleteEmptyFiles();
  } else {
    UNREACHABLE() << "Unexpected status file name: " << status_file_name;
  }
}

/**
 * Compacts metadata and data file pages and deletes resulting empty
 * files (if any exists). Compaction occurs in 3 idempotent phases
 * in order to enable graceful recovery if a crash/process interruption
 * occurs in the middle data compaction.
 *
 * Phase 1:
 * Create a status file that indicates initiation of this phase. Sort
 * metadata/data files in order of files with the lowest number of free
 * pages to those with the highest number of free pages. Copy over used
 * pages from files at the end of the sorted order (files with the
 * highest number of free pages) to those at the beginning of the
 * sorted order (files with the lowest number of free pages). Keep
 * destination/copied to pages as free while copying. Keep track of
 * copied source to destination page mapping. Write page mapping to
 * the status file (to be used during crash recovery if needed).
 *
 * Phase 2:
 * Rename status file to a file name that indicates initiation of this
 * phase. Go through page mapping and mark source/copied from pages
 * as free while making the destination/copied to pages as used.
 *
 * Phase 3:
 * Rename status file to a file name that indicates initiation of this
 * phase. Delete all empty files (files containing only free pages).
 * Delete status file.
 */
bool FileMgr::compactFiles() {
  heavyai::unique_lock<heavyai::shared_mutex> write_lock(files_rw_mutex_);

  if (fileMgrVersion_ == SIDECAR_METADATA_FILE_MGR_VERSION) {
    LOG(WARNING) << "Skipped physical file compaction for " << describeSelf()
                 << ": the durable metadata sidecar refers to the current files. "
                    "No files were packed. For an unsharded table, convert metadata "
                    "to physical pages first. For a sharded table, export the rows "
                    "and import them into a new sharded table.";
    return false;
  }
  readOnlyCheck("run file compaction");

  if (files_.empty()) {
    return true;
  }

  auto copy_pages_status_file_path = getFilePath(COPY_PAGES_STATUS);
  CHECK(!boost::filesystem::exists(copy_pages_status_file_path));
  std::ofstream status_file(copy_pages_status_file_path.string(),
                            std::ios::out | std::ios::binary);
  status_file.close();

  std::vector<PageMapping> page_mappings;
  std::set<Page> touched_pages;
  std::set<size_t> page_sizes;
  for (const auto& [file_id, file_info] : files_) {
    page_sizes.emplace(file_info->pageSize);
  }
  for (auto page_size : page_sizes) {
    sortAndCopyFilePagesForCompaction(page_size, page_mappings, touched_pages);
  }

  writePageMappingsToStatusFile(page_mappings);
  renameCompactionStatusFile(COPY_PAGES_STATUS, UPDATE_PAGE_VISIBILITY_STATUS);

  updateMappedPagesVisibility(page_mappings);
  renameCompactionStatusFile(UPDATE_PAGE_VISIBILITY_STATUS, DELETE_EMPTY_FILES_STATUS);

  deleteEmptyFiles();
  return true;
}

/**
 * Sorts all files with the given page size in ascending order of number of
 * free pages. Then copy over pages from files with more free pages to those
 * with less free pages. Leave destination/copied to pages as free when copying.
 * Record copied source and destination pages in page mapping.
 */
void FileMgr::sortAndCopyFilePagesForCompaction(size_t page_size,
                                                std::vector<PageMapping>& page_mappings,
                                                std::set<Page>& touched_pages) {
  std::vector<FileInfo*> sorted_file_infos;
  auto range = fileIndex_.equal_range(page_size);
  for (auto it = range.first; it != range.second; it++) {
    sorted_file_infos.emplace_back(files_.at(it->second).get());
  }
  if (sorted_file_infos.empty()) {
    return;
  }

  // Sort file infos in ascending order of free pages count i.e. from files with
  // the least number of free pages to those with the highest number of free pages.
  std::sort(sorted_file_infos.begin(),
            sorted_file_infos.end(),
            [](const FileInfo* file_1, const FileInfo* file_2) {
              return file_1->freePages.size() < file_2->freePages.size();
            });

  size_t destination_index = 0, source_index = sorted_file_infos.size() - 1;

  // For page copy destinations, skip files without free pages.
  while (destination_index < source_index &&
         sorted_file_infos[destination_index]->freePages.empty()) {
    destination_index++;
  }

  // For page copy sources, skip files with only free pages.
  while (destination_index < source_index &&
         sorted_file_infos[source_index]->freePages.size() ==
             sorted_file_infos[source_index]->numPages) {
    source_index--;
  }

  std::set<size_t> source_used_pages;
  CHECK(destination_index <= source_index);

  // Get the total number of free pages available for compaction
  int64_t total_free_pages{0};
  for (size_t i = destination_index; i <= source_index; i++) {
    total_free_pages += sorted_file_infos[i]->numFreePages();
  }

  while (destination_index < source_index) {
    if (source_used_pages.empty()) {
      // Populate source_used_pages with only used pages in the source file.
      auto source_file_info = sorted_file_infos[source_index];
      auto& free_pages = source_file_info->freePages;
      for (size_t page_num = 0; page_num < source_file_info->numPages; page_num++) {
        if (free_pages.find(page_num) == free_pages.end()) {
          source_used_pages.emplace(page_num);
        }
      }

      // Free pages of current source file will not be copy destinations
      total_free_pages -= source_file_info->numFreePages();
    }

    // Exit early if there are not enough free pages to empty the next file
    if (total_free_pages - static_cast<int64_t>(source_used_pages.size()) < 0) {
      return;
    }

    // Copy pages from source files to destination files
    auto dest_file_info = sorted_file_infos[destination_index];
    while (!source_used_pages.empty() && !dest_file_info->freePages.empty()) {
      // Get next page to copy
      size_t source_page_num = *source_used_pages.begin();
      source_used_pages.erase(source_page_num);

      Page source_page{sorted_file_infos[source_index]->fileId, source_page_num};
      copySourcePageForCompaction(source_page,
                                  sorted_file_infos[destination_index],
                                  page_mappings,
                                  touched_pages);
      total_free_pages--;
    }

    if (source_used_pages.empty()) {
      source_index--;
    }

    if (dest_file_info->freePages.empty()) {
      destination_index++;
    }
  }
}

/**
 * Copies a used page (indicated by the top of the source_used_pages set)
 * from the given source file to a free page in the given destination file.
 * Source and destination pages are recorded in the given page_mappings
 * vector after copying is done.
 */
void FileMgr::copySourcePageForCompaction(const Page& source_page,
                                          FileInfo* destination_file_info,
                                          std::vector<PageMapping>& page_mappings,
                                          std::set<Page>& touched_pages) {
  size_t destination_page_num = destination_file_info->getFreePage();
  CHECK_NE(destination_page_num, static_cast<size_t>(-1));
  Page destination_page{destination_file_info->fileId, destination_page_num};

  // Assert that the same pages are not copied or overridden multiple times
  CHECK(touched_pages.find(source_page) == touched_pages.end());
  touched_pages.emplace(source_page);

  CHECK(touched_pages.find(destination_page) == touched_pages.end());
  touched_pages.emplace(destination_page);

  auto header_size = copyPageWithoutHeaderSize(source_page, destination_page);
  page_mappings.emplace_back(static_cast<size_t>(source_page.fileId),
                             source_page.pageNum,
                             header_size,
                             static_cast<size_t>(destination_page.fileId),
                             destination_page.pageNum);
}

/**
 * Copies content of source_page to destination_page without copying
 * over the source_page header size. The header size is instead
 * returned by the method. Not copying over the header size
 * enables a use case where destination_page has all the content of
 * the source_page but is still marked as a free page.
 */
int32_t FileMgr::copyPageWithoutHeaderSize(const Page& source_page,
                                           const Page& destination_page) {
  FileInfo* source_file_info = getFileInfoForFileId(source_page.fileId);
  CHECK(source_file_info);
  CHECK_EQ(source_file_info->fileId, source_page.fileId);

  FileInfo* destination_file_info = getFileInfoForFileId(destination_page.fileId);
  CHECK(destination_file_info);
  CHECK_EQ(destination_file_info->fileId, destination_page.fileId);
  CHECK_EQ(source_file_info->pageSize, destination_file_info->pageSize);

  auto page_size = source_file_info->pageSize;
  auto buffer = std::make_unique<int8_t[]>(page_size);
  size_t bytes_read =
      source_file_info->read(source_page.pageNum * page_size, page_size, buffer.get());
  CHECK_EQ(page_size, bytes_read);

  auto header_size_offset = sizeof(int32_t);
  size_t bytes_written = destination_file_info->write(
      (destination_page.pageNum * page_size) + header_size_offset,
      page_size - header_size_offset,
      buffer.get() + header_size_offset);
  CHECK_EQ(page_size - header_size_offset, bytes_written);
  return reinterpret_cast<int32_t*>(buffer.get())[0];
}

/**
 * Goes through the given page mapping and marks source/copied from pages as free
 * while marking destination/copied to pages as used (by setting the header size).
 */
void FileMgr::updateMappedPagesVisibility(const std::vector<PageMapping>& page_mappings) {
  for (const auto& page_mapping : page_mappings) {
    auto destination_file = getFileInfoForFileId(page_mapping.destination_file_id);

    // Set destination page header size
    auto header_size = page_mapping.source_page_header_size;
    CHECK_GT(header_size, 0);
    destination_file->write(
        page_mapping.destination_page_num * destination_file->pageSize,
        sizeof(PageHeaderSizeType),
        reinterpret_cast<int8_t*>(&header_size));
    auto source_file = getFileInfoForFileId(page_mapping.source_file_id);

    // Free source page
    PageHeaderSizeType free_page_header_size{0};
    source_file->write(page_mapping.source_page_num * source_file->pageSize,
                       sizeof(PageHeaderSizeType),
                       reinterpret_cast<int8_t*>(&free_page_header_size));
    source_file->freePageDeferred(page_mapping.source_page_num);
  }

  for (const auto& file_info_entry : files_) {
    int32_t status = file_info_entry.second->syncToDisk();
    if (status != 0) {
      LOG(FATAL) << "Could not sync file to disk";
    }
  }
}

/**
 * Deletes files that contain only free pages. Also deletes the compaction
 * status file.
 */
void FileMgr::deleteEmptyFiles() {
  for (const auto& [file_id, file_info] : files_) {
    CHECK_EQ(file_id, file_info->fileId);
    if (file_info->freePages.size() == file_info->numPages) {
      fclose(file_info->f);
      file_info->f = nullptr;
      auto file_path = get_data_file_path(fileMgrBasePath_, file_id, file_info->pageSize);
      readOnlyCheck("delete file", file_path);
      boost::filesystem::remove(get_legacy_data_file_path(file_path));
      boost::filesystem::remove(file_path);
    }
  }

  auto status_file_path = getFilePath(DELETE_EMPTY_FILES_STATUS);
  CHECK(boost::filesystem::exists(status_file_path));
  readOnlyCheck("delete file", status_file_path.string());
  boost::filesystem::remove(status_file_path);
}

/**
 * Serializes a page mapping vector to expected status file. Page
 * mapping vector is serialized in the following format:
 * [{page mapping vector size}, {page mapping vector data bytes ...}]
 */
void FileMgr::writePageMappingsToStatusFile(
    const std::vector<PageMapping>& page_mappings) {
  auto file_path = getFilePath(COPY_PAGES_STATUS);

  readOnlyCheck("write file", file_path.string());

  CHECK(boost::filesystem::exists(file_path));
  CHECK(boost::filesystem::is_empty(file_path));
  std::ofstream status_file{file_path.string(), std::ios::out | std::ios::binary};
  int64_t page_mappings_count = page_mappings.size();
  status_file.write(reinterpret_cast<const char*>(&page_mappings_count), sizeof(int64_t));
  status_file.write(reinterpret_cast<const char*>(page_mappings.data()),
                    page_mappings_count * sizeof(PageMapping));
  status_file.close();
}

/**
 * Deserializes a page mapping vector from expected status file.
 */
std::vector<PageMapping> FileMgr::readPageMappingsFromStatusFile() {
  auto file_path = getFilePath(UPDATE_PAGE_VISIBILITY_STATUS);
  CHECK(boost::filesystem::exists(file_path));
  std::ifstream status_file{file_path.string(),
                            std::ios::in | std::ios::binary | std::ios::ate};
  CHECK(status_file.is_open());
  size_t file_size = status_file.tellg();
  status_file.seekg(0, std::ios::beg);
  CHECK_GE(file_size, sizeof(int64_t));

  int64_t page_mappings_count;
  status_file.read(reinterpret_cast<char*>(&page_mappings_count), sizeof(int64_t));
  auto page_mappings_byte_size = file_size - sizeof(int64_t);
  CHECK_EQ(page_mappings_byte_size % sizeof(PageMapping), static_cast<size_t>(0));
  CHECK_EQ(static_cast<size_t>(page_mappings_count),
           page_mappings_byte_size / sizeof(PageMapping));

  std::vector<PageMapping> page_mappings(page_mappings_count);
  status_file.read(reinterpret_cast<char*>(page_mappings.data()),
                   page_mappings_byte_size);
  status_file.close();
  return page_mappings;
}

/**
 * Renames a given status file name to a new given file name.
 */
void FileMgr::renameCompactionStatusFile(const char* const from_status,
                                         const char* const to_status) {
  auto from_status_file_path = getFilePath(from_status);
  auto to_status_file_path = getFilePath(to_status);

  readOnlyCheck("write file", from_status_file_path.string());

  CHECK(boost::filesystem::exists(from_status_file_path));
  CHECK(!boost::filesystem::exists(to_status_file_path));
  boost::filesystem::rename(from_status_file_path, to_status_file_path);
}

// Methods that enable override of number of pages per data/metadata files
// for use in unit tests.
void FileMgr::setNumPagesPerDataFile(size_t num_pages) {
  num_pages_per_data_file_ = num_pages;
}

void FileMgr::setNumPagesPerMetadataFile(size_t num_pages) {
  num_pages_per_metadata_file_ = num_pages;
}

void FileMgr::syncFilesToDisk() {
  heavyai::shared_lock<heavyai::shared_mutex> files_read_lock(files_rw_mutex_);
  for (const auto& file_info_entry : files_) {
    int32_t status = file_info_entry.second->syncToDisk();
    CHECK(status == 0) << "Could not sync file to disk";
  }
}

void FileMgr::initializeNumThreads(size_t num_reader_threads) {
  // # of threads is based on # of cores on the host
  const auto num_hardware_based_threads =
      file_io_thread_limit(std::thread::hardware_concurrency());
  if (num_reader_threads == 0 || num_reader_threads > num_hardware_based_threads) {
    // # of threads has not been defined by user
    num_reader_threads_ = num_hardware_based_threads;
  } else {
    num_reader_threads_ = num_reader_threads;
  }
}

void FileMgr::freePages() {
  heavyai::unique_lock<heavyai::shared_mutex> free_pages_write_lock(mutex_free_page_);
  for (auto& free_page : free_pages_) {
    free_page.first->freePageDeferred(free_page.second);
  }
  free_pages_.clear();
}

FileBuffer* FileMgr::allocateBuffer(const size_t page_size,
                                    const ChunkKey& key,
                                    const size_t num_bytes) {
  return new FileBuffer(this, page_size, key, num_bytes);
}

FileBuffer* FileMgr::allocateBuffer(
    const ChunkKey& key,
    const std::vector<HeaderInfo>::const_iterator& headerStartIt,
    const std::vector<HeaderInfo>::const_iterator& headerEndIt,
    const std::vector<int8_t>* metadataPayload) {
  return new FileBuffer(this, key, headerStartIt, headerEndIt, metadataPayload);
}

// Checks if a page should be deleted or recovered.  Returns true if page was deleted.
bool FileMgr::updatePageIfDeleted(FileInfo* file_info,
                                  ChunkKey& chunk_key,
                                  int32_t contingent,
                                  int32_t page_epoch,
                                  int32_t page_num) {
  // If the parent FileMgr has a fileMgrKey, then all keys are locked to one table and
  // can be set from the manager.
  auto [db_id, tb_id] = get_fileMgrKey();
  chunk_key[CHUNK_KEY_DB_IDX] = db_id;
  chunk_key[CHUNK_KEY_TABLE_IDX] = tb_id;

  auto table_epoch = epoch(db_id, tb_id);

  if (is_page_deleted_with_checkpoint(table_epoch, page_epoch, contingent)) {
    if (!g_read_only && !g_multi_instance) {
      // Read-only mode can find pages like this if the server was previously run in
      // write-mode but is not allowed to free them.
      file_info->freePageImmediate(page_num);
    }
    return true;
  }

  // Recover page if it was deleted but not checkpointed.
  if (is_page_deleted_without_checkpoint(table_epoch, page_epoch, contingent)) {
    if (!g_read_only && !g_multi_instance) {
      // Read-only mode can find pages like this if the server was previously run in
      // write-mode but is not allowed to free them.
      file_info->recoverPage(chunk_key, page_num);
    }
  }
  return false;
}

FileBuffer* FileMgr::getOrCreateBuffer(const ChunkKey& key) {
  FileBuffer* buf;
  heavyai::unique_lock<heavyai::TrackedSharedMutex> chunkIndexWriteLock(chunkIndexMutex_);
  auto chunk_it = chunkIndex_.find(key);
  if (chunk_it == chunkIndex_.end()) {
    buf = createBufferUnlocked(key);
  } else {
    buf = getBufferUnlocked(key);
  }
  return buf;
}

bool FileMgr::writeDirtyBuffers(std::optional<TableMetadataPolicy> target) {
  // Snapshot candidate buffers under the index lock, then write their metadata
  // after releasing it: writeMetadata reaches requestFreePage, which needs the
  // index lock — holding the index across the write would deadlock against a
  // writer holding pin_mutex_ and waiting on the index. pin_mutex_ (not a pin)
  // guards each buffer's lifetime across the release: deleters and evictors
  // can only try-lock it, so a held pin scope keeps the buffer alive and
  // serializes the metadata write against its writers — without tripping
  // freePages' pin_count_ guard.
  const bool check_gdeflate = may_have_gdeflate_.load();
  bool writes_gdeflate = false;
  std::vector<std::unique_lock<std::recursive_mutex>> dirty_locks;
  std::vector<FileBuffer*> dirty_bufs;
  {
    heavyai::unique_lock<heavyai::TrackedSharedMutex> chunk_index_write_lock(
        chunkIndexMutex_);
    for (auto [key, buf] : chunkIndex_) {
      if (buf->pendingStorageCompressionConfig_ ||
          (buf->initial_storage_compression_ && buf->isDirty()) || target) {
        auto pin_lock = buf->tryLockPinMutex();
        if (pin_lock.owns_lock()) {
          dirty_locks.push_back(std::move(pin_lock));
          dirty_bufs.push_back(buf);
        }
      }
    }
  }
  for (size_t i = 0; i < dirty_bufs.size(); ++i) {
    auto* buf = dirty_bufs[i];
    if (buf->pendingStorageCompressionConfig_) {
      buf->finalizePendingStorageCompression(epoch());
    }
    if (buf->isDirty() || target) {
      const bool sidecar =
          target ? (*target == TableMetadataPolicy::SidecarOnly && buf->hasDataPages())
                 : buf->shouldWriteMetadataSidecarOnly();
      if (buf->isDirty() || sidecar != buf->usesMetadataSidecarOnly()) {
        if (sidecar && fileMgrVersion_ != SIDECAR_METADATA_FILE_MGR_VERSION) {
          setFileMgrVersion(SIDECAR_METADATA_FILE_MGR_VERSION);
        }
        buf->writeMetadata(epoch(), sidecar);
        buf->clearDirtyBits();
      }
    }
    if (check_gdeflate && !writes_gdeflate && buf->isGdeflateStorageCompressed()) {
      writes_gdeflate = true;
    }
    dirty_locks[i].unlock();
  }
  return writes_gdeflate;
}

size_t FileMgr::getNumChunks() {
  heavyai::shared_lock<heavyai::TrackedSharedMutex> read_lock(chunkIndexMutex_);
  return chunkIndex_.size();
}

boost::filesystem::path FileMgr::getFilePath(const std::string& file_name) const {
  return boost::filesystem::path(fileMgrBasePath_) / file_name;
}

FILE* FileMgr::createFile(const std::string& full_path,
                          const size_t requested_file_size) const {
  readOnlyCheck("create file", full_path);
  return create(full_path, requested_file_size);
}

std::pair<FILE*, std::string> FileMgr::createFile(const std::string& base_path,
                                                  const int file_id,
                                                  const size_t page_size,
                                                  const size_t num_pages) const {
  readOnlyCheck("create file", get_data_file_path(base_path, file_id, page_size));
  return create(base_path, file_id, page_size, num_pages);
}

size_t FileMgr::writeFile(FILE* f,
                          const size_t offset,
                          const size_t size,
                          const int8_t* buf) const {
  readOnlyCheck("write file");
  return write(f, offset, size, buf);
}

void FileMgr::readOnlyCheck(const std::string& action,
                            const std::optional<std::string>& file_name) const {
  CHECK(!g_read_only) << "Error trying to " << action
                      << (file_name.has_value() ? (": '" + file_name.value() + "'") : "")
                      << ".  Not allowed in read only mode.";
}

size_t FileMgr::num_pages_per_data_file_{DEFAULT_NUM_PAGES_PER_DATA_FILE};
size_t FileMgr::num_pages_per_metadata_file_{DEFAULT_NUM_PAGES_PER_METADATA_FILE};
}  // namespace File_Namespace
