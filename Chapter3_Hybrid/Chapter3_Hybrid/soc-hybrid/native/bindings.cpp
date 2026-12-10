#include "core.hpp"
#include "pdb_validation.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using Batch = py::array_t<uint8_t, py::array::c_style>;
// Copy while GIL is held. Native loops never retain borrowed mutable NumPy memory.
std::vector<hybrid::State> read_batch(const Batch &input) {
    if (input.ndim() != 2 || input.shape(1) != 41)
        throw std::invalid_argument("Expected uint8 C-contiguous [N,41]");
    std::vector<hybrid::State> rows(input.shape(0));
    for (size_t i = 0; i < rows.size(); ++i) {
        std::memcpy(rows[i].data(), input.data() + 41 * i, 41);
        hybrid::validate(rows[i]);
    }
    return rows;
}
hybrid::State read_one(const Batch &x) {
    auto rows = read_batch(x);
    if (rows.size() != 1)
        throw std::invalid_argument("Expected [1,41]");
    return rows[0];
}
PYBIND11_MODULE(_native, m) {
    m.attr("ENV_VERSION") = 2;
    m.def("inspect_pdb", [](const std::string& path, bool corners, uint64_t samples,
                           uint64_t seed, bool exhaustive) {
        hybrid::PDBValidation stats;
        {py::gil_scoped_release release;stats=hybrid::inspect_pdb(path,corners,samples,seed,exhaustive);}
        py::dict out;out["histogram"]=stats.histogram;out["sampled_known_states"]=stats.sampled;
        out["checked_edges"]=stats.checked_edges;out["unknown_entries"]=stats.histogram[15];
        out["complete"]=(stats.histogram[15]==0);out["exhaustive"]=exhaustive;return out;
    }, py::arg("path"),py::arg("corners"),py::arg("samples")=10000,
       py::arg("seed")=20261104,py::arg("exhaustive")=false);

    m.def("move_signature", [] {
        std::string bytes;
        auto root = hybrid::solved();
        for (int a = 0; a < 18; ++a) {
            auto s = hybrid::move(root, a);
            bytes.append(reinterpret_cast<const char *>(s.data()), 41);
        }
        return py::bytes(bytes);
    });
    m.def(
        "expand",
        [](const Batch &input) {
            auto rows = read_batch(input);
            py::array_t<uint8_t> result(
                {static_cast<py::ssize_t>(rows.size()), py::ssize_t(18), py::ssize_t(41)});
            auto *dst = result.mutable_data();
            {
                py::gil_scoped_release release;
                for (size_t i = 0; i < rows.size(); ++i)
                    for (int a = 0; a < 18; ++a) {
                        auto s = hybrid::move(rows[i], a);
                        std::memcpy(dst + (i * 18 + a) * 41, s.data(), 41);
                    }
            }
            return result;
        },
        py::arg("states").noconvert());
    py::class_<hybrid::Core>(m, "Core")
        .def(py::init<int, size_t, const std::string &, const std::string &>(),
             py::arg("radius") = 4, py::arg("cap") = 1000000, py::arg("corner_pdb") = "",
             py::arg("edge_pdb") = "", py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("radius", [](const hybrid::Core &c) { return c.radius; })
        .def_property_readonly("exact_size", &hybrid::Core::exact_size)
        .def(
            "evaluate",
            [](const hybrid::Core &c, const Batch &x) {
                auto rows = read_batch(x);
                py::array_t<int32_t> out({static_cast<py::ssize_t>(rows.size()), py::ssize_t(2)});
                auto *dst = out.mutable_data();
                {
                    py::gil_scoped_release release;
                    for (size_t i = 0; i < rows.size(); ++i) {
                        dst[2 * i] = c.exact_distance(rows[i]);
                        dst[2 * i + 1] = c.lower_bound(rows[i]);
                    }
                }
                return out;
            },
            py::arg("states").noconvert())
        .def(
            "suffix",
            [](const hybrid::Core &c, const Batch &x) {
                auto s = read_one(x);
                py::gil_scoped_release release;
                return c.suffix(s);
            },
            py::arg("state").noconvert())
        .def(
            "ida",
            [](const hybrid::Core &c, const Batch &x, int depth, uint64_t nodes, double seconds) {
                auto s = read_one(x);
                hybrid::SearchResult r;
                {
                    py::gil_scoped_release release;
                    r = c.ida(s, depth, nodes, seconds);
                }
                py::dict out;
                out["status"] = r.status;
                out["moves"] = r.moves;
                out["nodes"] = r.nodes;
                out["completed_bound"] = r.completed_bound;
                return out;
            },
            py::arg("state").noconvert(), py::arg("max_depth") = 30, py::arg("max_nodes") = 1000000,
            py::arg("seconds") = 30.0);
}
