// Count distinct supervised-training bigrams before and after upstream bucketing.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "dictionary.h"

class BigramDictionary : public fasttext::Dictionary {
 public:
  using fasttext::Dictionary::Dictionary;

  size_t occupiedBuckets(int32_t bucket, const std::vector<uint64_t>& bigrams) {
    args_->bucket = bucket;
    std::vector<int32_t> wordHashes;
    for (int32_t word = 0; word < nwords(); ++word) {
      wordHashes.push_back(hash(getWord(word)));
    }

    std::vector<bool> occupied(bucket);
    std::vector<int32_t> hashes(2), features;
    for (const uint64_t pair : bigrams) {
      hashes[0] = wordHashes.at(pair >> 32);
      hashes[1] = wordHashes.at(static_cast<uint32_t>(pair));
      features.clear();
      addWordNgrams(features, hashes, 2);
      occupied.at(features.at(0) - nwords()) = true;
    }
    return std::count(occupied.begin(), occupied.end(), true);
  }
};

int main(int argc, char** argv) {
  try {
    if (argc < 3) {
      throw std::invalid_argument("usage: fasttext_bucket_collisions TRAIN BUCKET [BUCKET ...]");
    }
    std::ifstream input(argv[1]);
    if (!input) {
      throw std::runtime_error("Cannot open the training file");
    }

    auto args = std::make_shared<fasttext::Args>();
    args->model = fasttext::model_name::sup;
    args->minCount = 1;
    args->wordNgrams = 1;  // Read exact unigram IDs, then bucket adjacent pairs separately.
    args->bucket = args->minn = args->maxn = args->verbose = 0;
    BigramDictionary dictionary(args);
    dictionary.readFromFile(input);
    input.clear();
    input.seekg(0);

    std::vector<uint64_t> bigrams;
    std::vector<int32_t> words, labels;
    while (input.peek() != std::char_traits<char>::eof()) {
      const auto tokens = dictionary.getLine(input, words, labels);
      if (labels.size() != 1 || static_cast<size_t>(tokens) != words.size() + labels.size()) {
        throw std::runtime_error("Training row has an unknown token or an unexpected label count");
      }
      for (size_t i = 1; i < words.size(); ++i) {
        bigrams.push_back((uint64_t(words[i - 1]) << 32) | uint32_t(words[i]));
      }
    }
    std::sort(bigrams.begin(), bigrams.end());
    bigrams.erase(std::unique(bigrams.begin(), bigrams.end()), bigrams.end());
    if (bigrams.empty()) {
      throw std::runtime_error("No training bigrams");
    }

    std::cout << bigrams.size() << '\n';
    for (int i = 2; i < argc; ++i) {
      const int bucket = std::stoi(argv[i]);
      if (bucket <= 0) {
        throw std::invalid_argument("Bucket sizes must be positive");
      }
      std::cout << bucket << ' ' << dictionary.occupiedBuckets(bucket, bigrams) << '\n';
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
