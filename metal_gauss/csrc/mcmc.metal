#include <metal_stdlib>
using namespace metal;

// MCMC's exploration noise (mcmc.add_noise), in one pass. In torch it is about
// 15 kernels over the active splats every step -- sigmoid, the opacity gate,
// exp, the quaternion normalise, two cross products, the update -- each
// writing a full temporary: 2.96 ms at 600k on an M5, for a step that reads
// 14 floats per splat and writes 3 (#64).
//
// The noise draw stays in torch (the caller passes it in), so a seeded run
// draws the same numbers as before. The arithmetic follows _add_noise_torch's
// order term by term; what cannot match is rounding, since torch rounds each
// intermediate tensor to float32 and this keeps them in registers.

struct NoiseP {
    uint  n;        // active rows
    float lr;       // the current means learning rate
    float weight;   // noise weight (4e4 by default)
    float gate;     // opacity below which a splat explores
};

kernel void mcmc_add_noise(device float*       means      [[buffer(0)]],
                           device const float* quats      [[buffer(1)]],
                           device const float* log_scales [[buffer(2)]],
                           device const float* logit_opac [[buffer(3)]],
                           device const float* eps        [[buffer(4)]],
                           constant NoiseP&    P          [[buffer(5)]],
                           uint i [[thread_position_in_grid]])
{
    if (i >= P.n) return;

    const float opac = 1.0f / (1.0f + exp(-logit_opac[i]));
    // sigmoid(-100 (opac - gate)): ~1 for near-transparent splats, ~0 for the rest
    const float gate = 1.0f / (1.0f + exp(100.0f * (opac - P.gate)));

    const float3 s = exp(float3(log_scales[3 * i], log_scales[3 * i + 1], log_scales[3 * i + 2]));
    const float3 e = float3(eps[3 * i], eps[3 * i + 1], eps[3 * i + 2]) * s;

    // Rotate e into the splat's frame, v' = v + 2w(u x v) + 2u x (u x v), with
    // the quaternion normalised as stored rows are not.
    float4 q = float4(quats[4 * i], quats[4 * i + 1], quats[4 * i + 2], quats[4 * i + 3]);
    q = q / max(length(q), 1e-12f);
    const float3 u = q.yzw;
    const float3 t = 2.0f * cross(u, e);
    const float3 world = e + q.x * t + cross(u, t);

    const float3 d = ((world * gate) * P.lr) * P.weight;
    means[3 * i]     += d.x;
    means[3 * i + 1] += d.y;
    means[3 * i + 2] += d.z;
}
