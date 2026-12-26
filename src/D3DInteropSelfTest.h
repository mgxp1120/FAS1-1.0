#pragma once

namespace ars1 {

// Validates D3D11 -> D3D12 shared-texture opening and shared-fence handoff.
// This is a prerequisite test for the future GPU-resident DirectML path.
bool RunD3DInteropSelfTest();

} // namespace ars1
