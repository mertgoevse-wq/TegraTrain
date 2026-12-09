#pragma once

#include "st/train.hpp"

#include <memory>

namespace st {

// Requires a mounted RomFS. Returns null unless the device passes
// forward/backward parity.
std::unique_ptr<LinearBackend> make_deko_backend();

} // namespace st
