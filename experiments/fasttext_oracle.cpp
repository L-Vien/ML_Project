#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "fasttext.h"

template <typename T>
void print_list(const std::vector<T>& items) {
  for (size_t i = 0; i < items.size(); ++i) {
    if (i != 0) {
      std::cout << ' ';
    }
    std::cout << items[i];
  }
}

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      throw std::runtime_error("Usage: fasttext_oracle MODEL < probe_text");
    }
    fasttext::FastText model;
    model.loadModel(argv[1]);
    const auto dictionary = model.getDictionary();
    const auto args = model.getArgs();
    if (args.model != fasttext::model_name::sup || args.minn != 0 || args.maxn != 0) {
      throw std::runtime_error("Expected a supervised model without character subwords");
    }
    std::cout << "config\t" << args.wordNgrams << '\t' << args.bucket << '\t'
              << args.minCount << '\t' << args.minn << '\t' << args.maxn << '\n';
    for (int32_t id = 0; id < dictionary->nwords(); ++id) {
      std::cout << "word\t" << id << '\t' << dictionary->getWord(id) << '\n';
    }

    std::string text;
    while (std::getline(std::cin, text)) {
      // Present a physical newline so fastText emits EOS even on an empty line.
      std::istringstream input(text + '\n');
      std::vector<int32_t> features, labels;
      dictionary->getLine(input, features, labels);

      // Diagnostics use upstream tokenization and lookup. The feature IDs
      // above come exclusively from the real supervised getLine overload.
      std::istringstream token_input(text + '\n');
      std::vector<std::string> unigram_tokens, ngram_tokens;
      std::vector<uint32_t> token_hashes;
      std::string token;
      while (dictionary->readWord(token_input, token)) {
        const uint32_t hash = dictionary->hash(token);
        const int32_t id = dictionary->getId(token, hash);
        const auto type = id < 0 ? dictionary->getType(token) : dictionary->getType(id);
        if (type == fasttext::entry_type::word) {
          ngram_tokens.push_back(token);
          token_hashes.push_back(hash);
          if (id >= 0) {
            unigram_tokens.push_back(token);
          }
        }
        if (token == fasttext::Dictionary::EOS) {
          break;
        }
      }

      std::cout << "probe\t";
      print_list(unigram_tokens);
      std::cout << '\t';
      print_list(ngram_tokens);
      std::cout << '\t';
      print_list(token_hashes);
      std::cout << '\t';
      print_list(features);
      std::cout << '\n';
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
