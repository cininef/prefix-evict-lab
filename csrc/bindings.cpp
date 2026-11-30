// pybind11 bindings: prefixlab._ccache.RadixCache
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "radix_cache.hpp"

namespace py = pybind11;
using prefixlab::RadixCache;
using prefixlab::Token;

PYBIND11_MODULE(_ccache, m) {
  m.doc() = "C++17 block-level prefix cache with LRU/LFU/CostAware/ARC/ARCAged eviction";
  py::class_<RadixCache>(m, "RadixCache")
      .def(py::init<int, int, const std::string&>(), py::arg("num_blocks"),
           py::arg("block_size"), py::arg("policy"))
      .def("step",
           [](RadixCache& c, const std::vector<Token>& t) { return c.step(t.data(), t.size()); },
           py::arg("tokens"), "Serve one request; returns hit tokens.")
      .def(
          "run",
          [](RadixCache& c, const std::vector<std::vector<Token>>& trace) {
            std::vector<int64_t> hits;
            hits.reserve(trace.size());
            py::gil_scoped_release nogil;  // the whole replay runs without the GIL
            for (const auto& t : trace) hits.push_back(c.step(t.data(), t.size()));
            return hits;
          },
          py::arg("trace"), "Serve every request in order; returns per-request hit tokens.")
      .def(
          "run_flat",
          [](RadixCache& c, py::buffer tokens, py::buffer offsets) {
            py::buffer_info t = tokens.request(), o = offsets.request();
            if (t.ndim != 1 || o.ndim != 1 || t.itemsize != 8 || o.itemsize != 8 ||
                t.format != py::format_descriptor<int64_t>::format() ||
                o.format != py::format_descriptor<int64_t>::format())
              throw std::invalid_argument("tokens and offsets must be 1-D int64 buffers");
            const auto* tp = static_cast<const Token*>(t.ptr);
            const auto* op = static_cast<const int64_t*>(o.ptr);
            std::vector<int64_t> hits(o.shape[0] > 0 ? o.shape[0] - 1 : 0);
            py::gil_scoped_release nogil;
            for (size_t i = 0; i < hits.size(); ++i) {
              if (op[i] > op[i + 1] || op[i + 1] > t.shape[0])
                throw std::out_of_range("bad offsets");
              hits[i] = c.step(tp + op[i], size_t(op[i + 1] - op[i]));
            }
            return hits;
          },
          py::arg("tokens"), py::arg("offsets"),
          "Zero-copy replay: request i is tokens[offsets[i]:offsets[i+1]] (int64 buffers).")
      .def_property_readonly("num_evictions", &RadixCache::num_evictions)
      .def_property_readonly("eviction_ages", &RadixCache::eviction_ages)
      .def_property_readonly("num_cached_blocks", &RadixCache::num_cached_blocks)
      .def_property_readonly("block_size", &RadixCache::block_size)
      .def_property_readonly("policy_name", &RadixCache::policy_name);
}
