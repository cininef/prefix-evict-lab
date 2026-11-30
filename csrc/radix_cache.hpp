// C++17 port of prefixlab.radix_cache + prefixlab.policies.
//
// Same data structure and, by construction, the same eviction decisions as the
// Python reference: every policy orders candidates by the same key and breaks
// ties by insertion order (seq). tests/test_ccache_parity.py checks that the two
// give identical per-request hits on every workload.
//
// Block-granular prefix tree: each node owns one KV block of `block_size`
// tokens. Only unpinned leaves are evictable, so a cached prefix never has a
// hole. A request pins its matched path and its own new blocks while inserting.
#pragma once

#include <cmath>
#include <cstdint>
#include <list>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace prefixlab {

using Token = int64_t;
using Key = std::vector<Token>;

struct KeyHash {
  size_t operator()(const Key& k) const noexcept {
    uint64_t h = 1469598103934665603ull;  // FNV-1a over 64-bit tokens
    for (Token t : k) {
      h ^= static_cast<uint64_t>(t);
      h *= 1099511628211ull;
    }
    return static_cast<size_t>(h);
  }
};

inline uint64_t mix(uint64_t x) {  // splitmix64 finalizer
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// Stable prefix id: hash of (parent prefix id, this block's tokens).
inline uint64_t chain_pid(uint64_t parent, const Key& k) {
  return mix(parent ^ (static_cast<uint64_t>(KeyHash{}(k)) * 0x9e3779b97f4a7c15ull));
}

struct Node {
  Key key;
  Node* parent = nullptr;
  int block = -1;
  int depth = 0;
  std::unordered_map<Key, std::unique_ptr<Node>, KeyHash> children;
  int ref_count = 0;
  int64_t last_access = 0;
  int64_t hit_count = 0;
  int64_t created = 0;
  int64_t seq = 0;
  uint64_t pid = 0;
};

class BlockAllocator {
 public:
  explicit BlockAllocator(int n) : num_blocks_(n) {
    if (n <= 0) throw std::invalid_argument("num_blocks must be positive");
    free_.reserve(n);
    for (int b = n - 1; b >= 0; --b) free_.push_back(b);
  }
  bool empty() const { return free_.empty(); }
  int allocate() {
    int b = free_.back();
    free_.pop_back();
    return b;
  }
  void release(int b) { free_.push_back(b); }
  int num_free() const { return static_cast<int>(free_.size()); }
  int num_blocks() const { return num_blocks_; }

 private:
  int num_blocks_;
  std::vector<int> free_;
};

// ---------------------------------------------------------------- policies
// A policy sees hooks from the cache and picks the victim among evictable leaves.
class Policy {
 public:
  virtual ~Policy() = default;
  virtual std::string name() const = 0;
  virtual void on_insert(Node*, int64_t) {}
  virtual void on_hit(Node*, int64_t) {}
  virtual void on_evict(Node*, int64_t) {}
  virtual Node* choose(const std::vector<Node*>& leaves, int64_t now) = 0;
};

// Min over leaves by (key(node), seq); Key returns a comparable tuple-like value.
template <class F>
Node* argmin(const std::vector<Node*>& v, F key) {
  Node* best = nullptr;
  decltype(key(v[0])) bk{};
  for (Node* n : v) {
    auto k = key(n);
    if (!best || k < bk || (!(bk < k) && n->seq < best->seq)) {
      best = n;
      bk = k;
    }
  }
  return best;
}

class LRU : public Policy {
 public:
  std::string name() const override { return "lru"; }
  Node* choose(const std::vector<Node*>& l, int64_t) override {
    return argmin(l, [](Node* n) { return n->last_access; });
  }
};

class LFU : public Policy {
 public:
  std::string name() const override { return "lfu"; }
  Node* choose(const std::vector<Node*>& l, int64_t) override {
    return argmin(l, [](Node* n) { return std::make_pair(n->hit_count, n->last_access); });
  }
};

class CostAware : public Policy {
 public:
  explicit CostAware(double w = 0.1) : w_(w) {}
  std::string name() const override { return "cost_aware"; }
  Node* choose(const std::vector<Node*>& l, int64_t) override {
    return argmin(l, [this](Node* n) {
      double cost = 1.0 + w_ * n->depth;
      return std::make_pair((n->hit_count + 1) * cost, n->last_access);
    });
  }

 private:
  double w_;
};

// Ghost list with OrderedDict semantics: insertion order, re-insert keeps position.
class Ghosts {
 public:
  bool contains(uint64_t pid) const { return pos_.count(pid) > 0; }
  void erase(uint64_t pid) {
    auto it = pos_.find(pid);
    if (it != pos_.end()) {
      order_.erase(it->second);
      pos_.erase(it);
    }
  }
  void add(uint64_t pid) {
    if (contains(pid)) return;
    order_.push_back(pid);
    pos_[pid] = std::prev(order_.end());
  }
  void pop_oldest() {
    pos_.erase(order_.front());
    order_.pop_front();
  }
  size_t size() const { return order_.size(); }

 private:
  std::list<uint64_t> order_;
  std::unordered_map<uint64_t, std::list<uint64_t>::iterator> pos_;
};

// ARC adapted to the prefix tree; see prefixlab.policies.ARC for the rationale.
class ARC : public Policy {
 public:
  std::string name() const override { return "arc"; }
  double p = 0.0;
  int64_t c = 0, live = 0, choices = 0, fallbacks = 0;

  void on_insert(Node* n, int64_t) override {
    ++live;
    if (b1_.contains(n->pid)) {
      p = std::min<double>(c, p + std::max(1.0, double(b2_.size()) / double(b1_.size())));
      b1_.erase(n->pid);
      t2_.insert(n);
    } else if (b2_.contains(n->pid)) {
      p = std::max(0.0, p - std::max(1.0, double(b1_.size()) / double(b2_.size())));
      b2_.erase(n->pid);
      t2_.insert(n);
    }
  }
  void on_hit(Node* n, int64_t) override { t2_.insert(n); }
  void on_evict(Node* n, int64_t) override {
    --live;
    Ghosts& g = t2_.count(n) ? b2_ : b1_;
    t2_.erase(n);
    g.add(n->pid);
    while (g.size() > static_cast<size_t>(std::max<int64_t>(c, 1))) g.pop_oldest();
  }
  Node* choose(const std::vector<Node*>& leaves, int64_t now) override {
    if (c == 0) c = live;
    std::vector<Node*> t1, t2;
    for (Node* n : leaves) (t2_.count(n) ? t2 : t1).push_back(n);
    bool prefer_t1 = double(live - int64_t(t2_.size())) > p;
    const auto& preferred = prefer_t1 ? t1 : t2;
    ++choices;
    fallbacks += preferred.empty();
    const auto& pool = !preferred.empty() ? preferred : (!t1.empty() ? t1 : t2);
    return pick(pool, &pool == &t2, now);
  }

 protected:
  virtual Node* pick(const std::vector<Node*>& pool, bool, int64_t) {
    return argmin(pool, [](Node* n) { return n->last_access; });
  }
  std::unordered_set<Node*> t2_;
  Ghosts b1_, b2_;
};

// ARC whose T2 victim is ordered by a decayed hit score (log2 bucket), then recency.
class ARCAged : public ARC {
 public:
  explicit ARCAged(double half_life = 20.0) : hl_(half_life) {}
  std::string name() const override { return "arc_aged"; }

  void on_hit(Node* n, int64_t now) override {
    ARC::on_hit(n, now);
    score_[n] = {decayed(n, now) + 1.0, now};
  }
  void on_evict(Node* n, int64_t now) override {
    score_.erase(n);
    ARC::on_evict(n, now);
  }

 protected:
  Node* pick(const std::vector<Node*>& pool, bool is_t2, int64_t now) override {
    if (!is_t2) return ARC::pick(pool, false, now);
    return argmin(pool, [this, now](Node* n) {
      auto v = static_cast<uint64_t>(decayed(n, now) + 1.0);  // int() truncation
      int bits = v ? 64 - __builtin_clzll(v) : 0;             // int.bit_length()
      return std::make_pair(bits, n->last_access);
    });
  }

 private:
  double decayed(Node* n, int64_t now) const {
    auto it = score_.find(n);
    if (it == score_.end()) return 0.0;
    return it->second.first * std::pow(2.0, -double(now - it->second.second) / hl_);
  }
  double hl_;
  std::unordered_map<Node*, std::pair<double, int64_t>> score_;
};

inline std::unique_ptr<Policy> make_policy(const std::string& name) {
  if (name == "lru") return std::make_unique<LRU>();
  if (name == "lfu") return std::make_unique<LFU>();
  if (name == "cost_aware") return std::make_unique<CostAware>();
  if (name == "arc") return std::make_unique<ARC>();
  if (name == "arc_aged") return std::make_unique<ARCAged>();
  throw std::invalid_argument("unknown policy: " + name);
}

// ------------------------------------------------------------------- cache
class RadixCache {
 public:
  RadixCache(int num_blocks, int block_size, const std::string& policy)
      : bs_(block_size), alloc_(num_blocks), policy_(make_policy(policy)) {
    if (block_size <= 0) throw std::invalid_argument("block_size must be positive");
  }

  // One request: match the longest cached prefix, pin it, cache the remaining
  // full blocks, unpin. Returns the number of hit tokens.
  int64_t step(const Token* tok, size_t n) {
    std::vector<Node*> matched = match_prefix(tok, n);
    for (Node* m : matched) ++m->ref_count;
    insert(tok, n, matched);
    for (Node* m : matched) --m->ref_count;
    return static_cast<int64_t>(matched.size()) * bs_;
  }

  int64_t num_evictions() const { return num_evictions_; }
  const std::vector<int64_t>& eviction_ages() const { return eviction_ages_; }
  int num_cached_blocks() const { return alloc_.num_blocks() - alloc_.num_free(); }
  int block_size() const { return bs_; }
  std::string policy_name() const { return policy_->name(); }
  const Policy& policy() const { return *policy_; }

 private:
  std::vector<Node*> match_prefix(const Token* tok, size_t n) {
    ++clock_;
    std::vector<Node*> path;
    Node* node = &root_;
    Key key(bs_);
    for (size_t i = 0; i + bs_ <= n; i += bs_) {
      key.assign(tok + i, tok + i + bs_);
      auto it = node->children.find(key);
      if (it == node->children.end()) break;
      Node* child = it->second.get();
      child->last_access = clock_;
      child->hit_count += 1;
      policy_->on_hit(child, clock_);
      path.push_back(child);
      node = child;
    }
    return path;
  }

  void insert(const Token* tok, size_t n, const std::vector<Node*>& matched) {
    Node* node = matched.empty() ? &root_ : matched.back();
    std::vector<Node*> pinned;  // new and walked nodes, unpinned at the end
    for (size_t i = matched.size() * bs_; i + bs_ <= n; i += bs_) {
      Key key(tok + i, tok + i + bs_);
      auto it = node->children.find(key);
      if (it != node->children.end()) {
        Node* ex = it->second.get();
        ++ex->ref_count;
        pinned.push_back(ex);
        node = ex;
        continue;
      }
      int block = allocate_block();
      if (block < 0) break;
      auto child = std::make_unique<Node>();
      Node* c = child.get();
      c->parent = node;
      c->block = block;
      c->depth = node->depth + 1;
      c->last_access = clock_;
      c->created = clock_;
      c->seq = ++seq_;
      c->pid = chain_pid(node->pid, key);
      c->key = std::move(key);
      node->children.emplace(c->key, std::move(child));
      leaves_.erase(node);
      leaves_.insert(c);
      policy_->on_insert(c, clock_);
      ++c->ref_count;
      pinned.push_back(c);
      node = c;
    }
    for (Node* p : pinned) --p->ref_count;
  }

  int allocate_block() {
    if (alloc_.empty() && !evict_one()) return -1;
    return alloc_.allocate();
  }

  bool evict_one() {
    cand_.clear();
    for (Node* l : leaves_)
      if (l->ref_count == 0) cand_.push_back(l);
    if (cand_.empty()) return false;
    Node* v = policy_->choose(cand_, clock_);
    Node* parent = v->parent;
    leaves_.erase(v);
    if (parent->children.size() == 1 && parent != &root_) leaves_.insert(parent);
    alloc_.release(v->block);
    policy_->on_evict(v, clock_);  // before the node is freed
    ++num_evictions_;
    eviction_ages_.push_back(clock_ - v->created);
    parent->children.erase(parent->children.find(v->key));  // frees v
    return true;
  }

  int bs_;
  BlockAllocator alloc_;
  std::unique_ptr<Policy> policy_;
  Node root_;
  std::unordered_set<Node*> leaves_;
  std::vector<Node*> cand_;
  int64_t clock_ = 0, seq_ = 0, num_evictions_ = 0;
  std::vector<int64_t> eviction_ages_;
};

}  // namespace prefixlab
