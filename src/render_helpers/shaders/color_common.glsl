// Shared GLSL ES 1.00 color-management math for linear FP16 HDR/WCG compositing.
// All matrices are OpenGL column-major (`M * v`).

const float PQ_M1 = 0.1593017578125;      // 2610.0 / 16384.0
const float PQ_M2 = 78.84375;             // 2523.0 / 4096.0 * 128.0
const float PQ_C1 = 0.8359375;            // 3424.0 / 4096.0
const float PQ_C2 = 18.8515625;           // 2413.0 / 4096.0 * 32.0
const float PQ_C3 = 18.6875;              // 2392.0 / 4096.0 * 32.0
const float PQ_MAX_NITS = 10000.0;

float cm_safe_pow(float x, float p) {
    return x > 0.0 ? pow(x, p) : 0.0;
}

vec3 cm_safe_pow3(vec3 v, float p) {
    return vec3(cm_safe_pow(v.x, p), cm_safe_pow(v.y, p), cm_safe_pow(v.z, p));
}

float cm_signed_pow(float x, float p) {
    return sign(x) * cm_safe_pow(abs(x), p);
}

vec3 cm_signed_pow3(vec3 v, float p) {
    return vec3(cm_signed_pow(v.x, p), cm_signed_pow(v.y, p), cm_signed_pow(v.z, p));
}

float cm_pq_eotf_1(float e) {
    float c = clamp(e, 0.0, 1.0);
    if (c <= 0.0) {
        return 0.0;
    }
    float ep = pow(c, 1.0 / PQ_M2);
    float num = max(ep - PQ_C1, 0.0);
    float den = max(PQ_C2 - PQ_C3 * ep, 1e-12);
    return cm_safe_pow(num / den, 1.0 / PQ_M1) * PQ_MAX_NITS;
}

vec3 cm_pq_eotf(vec3 e) {
    return vec3(cm_pq_eotf_1(e.x), cm_pq_eotf_1(e.y), cm_pq_eotf_1(e.z));
}

float cm_pq_oetf_1(float nits) {
    float y = clamp(nits / PQ_MAX_NITS, 0.0, 1.0);
    if (y <= 0.0) {
        return 0.0;
    }
    float yp = pow(y, PQ_M1);
    return cm_safe_pow((PQ_C1 + PQ_C2 * yp) / (1.0 + PQ_C3 * yp), PQ_M2);
}

vec3 cm_pq_oetf(vec3 nits) {
    return vec3(cm_pq_oetf_1(nits.x), cm_pq_oetf_1(nits.y), cm_pq_oetf_1(nits.z));
}

float cm_srgb_positive_eotf(float c) {
    return c <= 0.04045 ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4);
}

vec3 cm_srgb_eotf(vec3 v) {
    return vec3(cm_srgb_positive_eotf(v.x), cm_srgb_positive_eotf(v.y), cm_srgb_positive_eotf(v.z));
}

float cm_srgb_oetf_1(float v) {
    float c = clamp(v, 0.0, 1.0);
    return c <= 0.0031308 ? (c * 12.92) : (1.055 * pow(c, 1.0 / 2.4) - 0.055);
}

vec3 cm_srgb_oetf(vec3 v) {
    return vec3(cm_srgb_oetf_1(v.x), cm_srgb_oetf_1(v.y), cm_srgb_oetf_1(v.z));
}

float cm_hlg_inv_oetf_1(float e) {
    float c = clamp(e, 0.0, 1.0);
    const float a = 0.17883277;
    const float b = 0.28466892; // 1.0 - 4.0 * a
    const float k = 0.55991073; // 0.5 - a * ln(4.0 * a)
    if (c <= 0.5) {
        return (c * c) / 3.0;
    }
    return (exp((c - k) / a) + b) / 12.0;
}

vec3 cm_hlg_eotf(vec3 e, vec3 src_luma, float peak_nits) {
    vec3 scene = vec3(cm_hlg_inv_oetf_1(e.x), cm_hlg_inv_oetf_1(e.y), cm_hlg_inv_oetf_1(e.z));
    float lw = max(peak_nits, 100.0);
    float gamma = 1.2 + 0.42 * (log(lw / 1000.0) * 0.4342944819032518);
    float ys = max(dot(scene, src_luma), 0.0);
    float ootf_gain = ys > 0.0 ? pow(ys, gamma - 1.0) : 0.0;
    return scene * ootf_gain * lw;
}

float cm_st240_eotf_1(float v) {
    float c = clamp(v, 0.0, 1.0);
    return c < 0.0913 ? (c / 4.0) : pow((c + 0.1115) / 1.1115, 1.0 / 0.45);
}

float cm_xvycc_eotf_1(float v) {
    float a = abs(v);
    float lin = a < 0.081 ? (a / 4.5) : pow((a + 0.099) / 1.099, 1.0 / 0.45);
    return sign(v) * lin;
}

float cm_log100_eotf_1(float v) {
    float c = clamp(v, 0.0, 1.0);
    return c <= 0.0 ? 0.0 : pow(10.0, (c - 1.0) * 2.0);
}

float cm_log316_eotf_1(float v) {
    float c = clamp(v, 0.0, 1.0);
    return c <= 0.0 ? 0.0 : pow(10.0, (c - 1.0) * 2.5);
}

// Decodes electrical RGB into optical linear RGB in cd/m² (nits).
// TF IDs match `crate::color::TransferFunction::shader_id()`.
vec3 cm_decode_to_nits(vec3 rgb, float tf, float tf_power, vec3 src_luma, vec4 src_lum) {
    float src_min = src_lum.x;
    float src_max = src_lum.y;
    float src_ref = src_lum.z;

    // 3: SMPTE ST 2084 PQ (absolute optical nits 0..10000)
    if (abs(tf - 3.0) < 0.5) {
        return cm_pq_eotf(rgb);
    }
    // 4: BT.2100 HLG (optical nits scaled by nominal peak)
    if (abs(tf - 4.0) < 0.5) {
        return cm_hlg_eotf(rgb, src_luma, src_max);
    }
    // 2: Extended linear (scRGB: 1.0 = src_ref nits, signed values allowed)
    if (abs(tf - 2.0) < 0.5) {
        return rgb * src_ref;
    }

    // Relative display-referred transfer functions -> [0, 1] -> [src_min, src_ref] nits.
    vec3 lin;
    if (abs(tf - 0.0) < 0.5) {
        lin = cm_safe_pow3(clamp(rgb, 0.0, 1.0), 2.2);
    } else if (abs(tf - 1.0) < 0.5) {
        lin = cm_safe_pow3(clamp(rgb, 0.0, 1.0), 2.8);
    } else if (abs(tf - 5.0) < 0.5) {
        lin = cm_srgb_eotf(clamp(rgb, 0.0, 1.0));
    } else if (abs(tf - 6.0) < 0.5) {
        lin = sign(rgb) * cm_srgb_eotf(abs(rgb));
    } else if (abs(tf - 7.0) < 0.5) {
        // ITU-R BT.1886
        float lb = pow(max(src_min, 0.0), 1.0 / 2.4);
        float lw = pow(max(src_max, src_min + 1.0), 1.0 / 2.4);
        float a = pow(lw - lb, 2.4);
        float b = lb / max(lw - lb, 1e-6);
        vec3 c = clamp(rgb, 0.0, 1.0);
        return a * cm_safe_pow3(max(c + vec3(b), 0.0), 2.4) * (src_ref / max(src_max, 1.0));
    } else if (abs(tf - 8.0) < 0.5) {
        lin = vec3(cm_st240_eotf_1(rgb.x), cm_st240_eotf_1(rgb.y), cm_st240_eotf_1(rgb.z));
    } else if (abs(tf - 9.0) < 0.5) {
        lin = vec3(cm_log100_eotf_1(rgb.x), cm_log100_eotf_1(rgb.y), cm_log100_eotf_1(rgb.z));
    } else if (abs(tf - 10.0) < 0.5) {
        lin = vec3(cm_log316_eotf_1(rgb.x), cm_log316_eotf_1(rgb.y), cm_log316_eotf_1(rgb.z));
    } else if (abs(tf - 11.0) < 0.5) {
        lin = vec3(cm_xvycc_eotf_1(rgb.x), cm_xvycc_eotf_1(rgb.y), cm_xvycc_eotf_1(rgb.z));
    } else if (abs(tf - 12.0) < 0.5) {
        lin = (52.37 / 48.0) * cm_safe_pow3(clamp(rgb, 0.0, 1.0), 2.6);
    } else {
        // 13: Arbitrary mirrored power curve
        lin = cm_signed_pow3(rgb, tf_power);
    }

    return mix(vec3(src_min), vec3(src_ref), lin);
}

// Column-major Oklab M2 (LMS' -> Lab) and M2^-1 (Lab -> LMS').
const mat3 OKLAB_M2 = mat3(
    vec3(0.2104542553, 1.9779984951, 0.0259040371),
    vec3(0.7936177850, -2.4285922050, 0.7827717662),
    vec3(-0.0040720468, 0.4505937099, -0.8086757660)
);
const mat3 OKLAB_M2_INV = mat3(
    vec3(1.0, 1.0, 1.0),
    vec3(0.3963377774, -0.1055613458, -0.0894841775),
    vec3(0.2158037573, -0.0638541728, -1.2914855480)
);

vec3 cm_rgb_to_oklab(vec3 rgb, mat3 rgb_to_lms) {
    vec3 lms = rgb_to_lms * rgb;
    vec3 lms_p = cm_signed_pow3(lms, 1.0 / 3.0);
    return OKLAB_M2 * lms_p;
}

vec3 cm_oklab_to_rgb(vec3 lab, mat3 lms_to_rgb) {
    vec3 lms_p = OKLAB_M2_INV * lab;
    vec3 lms = lms_p * lms_p * lms_p;
    return lms_to_rgb * lms;
}

// ITU-R BT.2390-11 Section 5.4.1 Hermite EETF in PQ space.
// Strictly identity below KS and preserves pure OLED black (0.0 -> 0.0 when dst_min == 0.0).
float cm_bt2390_eetf(float l_nits, float src_min, float src_max, float dst_min, float dst_max) {
    if (l_nits <= 0.0) {
        return max(dst_min, 0.0);
    }
    if (src_max <= dst_max * 1.001) {
        return clamp(l_nits, dst_min, dst_max);
    }

    float pq_src_min = cm_pq_oetf_1(max(src_min, 0.0));
    float pq_src_max = cm_pq_oetf_1(max(src_max, src_min + 1.0));
    float span = max(pq_src_max - pq_src_min, 1e-6);

    float pq_dst_min = cm_pq_oetf_1(max(dst_min, 0.0));
    float pq_dst_max = cm_pq_oetf_1(max(dst_max, dst_min + 1.0));

    float e1 = clamp((cm_pq_oetf_1(l_nits) - pq_src_min) / span, 0.0, 1.0);
    float min_lum = max((pq_dst_min - pq_src_min) / span, 0.0);
    float max_lum = clamp((pq_dst_max - pq_src_min) / span, 1e-4, 1.0);
    float ks = clamp(1.5 * max_lum - 0.5, 0.0, max_lum);

    float e2;
    if (e1 < ks) {
        e2 = e1;
    } else {
        float t = clamp((e1 - ks) / max(1.0 - ks, 1e-6), 0.0, 1.0);
        float t2 = t * t;
        float t3 = t2 * t;
        e2 = (2.0 * t3 - 3.0 * t2 + 1.0) * ks
           + (t3 - 2.0 * t2 + t) * (1.0 - ks)
           + (-2.0 * t3 + 3.0 * t2) * max_lum;
    }

    float e3 = e2;
    if (min_lum > 0.0) {
        float omt = 1.0 - e2;
        float omt2 = omt * omt;
        e3 = e2 + min_lum * omt2 * omt2;
    }

    return cm_pq_eotf_1(clamp(e3 * span + pq_src_min, 0.0, 1.0));
}

// Softly pulls negative out-of-gamut channels toward achromatic luminance without harsh clipping.
vec3 cm_soft_gamut_compress(vec3 rgb, vec3 luma_weights) {
    float min_c = min(rgb.x, min(rgb.y, rgb.z));
    if (min_c >= 0.0) {
        return rgb;
    }
    float y = max(dot(rgb, luma_weights), 0.0);
    if (y <= 1e-6) {
        return max(rgb, vec3(0.0));
    }
    // Scale chroma smoothly into gamut while preserving luminance Y.
    float t = y / (y - min_c);
    return max(mix(vec3(y), rgb, clamp(t, 0.0, 1.0)), vec3(0.0));
}

// Full surface-to-linear-scene color transform.
// Output is premultiplied optical linear RGB in target primaries where 1.0 = scene_white_nits.
vec4 cm_surface_to_linear_scene(
    vec4 sample_rgba,
    float src_tf,
    float src_tf_power,
    float alpha_mode,
    float limited_range,
    mat3 gamut_matrix,
    mat3 target_to_lms,
    mat3 lms_to_target,
    vec3 target_luma,
    vec3 src_luma,
    vec4 src_lum,
    vec4 dst_params
) {
    float a = clamp(sample_rgba.a, 0.0, 1.0);
    if (a <= 0.0) {
        return vec4(0.0);
    }

    vec3 rgb = sample_rgba.rgb;

    // 1. Undo electrical premultiplication before EOTF (default Wayland mode = 0).
    // Mode 1 = premultiplied optical (undo after EOTF), Mode 2 = straight alpha.
    if (alpha_mode < 0.5) {
        rgb = rgb / a;
    }

    // 2. Expand limited video quantization range [16/255 .. 235/255] -> [0 .. 1] if flagged.
    if (limited_range > 0.5) {
        rgb = (rgb - vec3(16.0 / 255.0)) * (255.0 / 219.0);
    }

    // 3. Decode electrical signal to optical linear nits in source primaries.
    vec3 nits = cm_decode_to_nits(rgb, src_tf, src_tf_power, src_luma, src_lum);

    // If optical premultiplied, unpremultiply in linear space before gamut/tonemapping.
    if (abs(alpha_mode - 1.0) < 0.5) {
        nits = nits / a;
    }

    // 4. Convert linear primaries (exact f64-computed matrix + Bradford adaptation if needed).
    nits = gamut_matrix * nits;

    float dst_min = dst_params.x;
    float dst_max = dst_params.y;
    float sdr_sat = dst_params.z;
    float flags = dst_params.w;

    float is_hdr = step(0.5, mod(flags, 2.0));
    float enable_tonemap = step(0.5, mod(floor(flags * 0.5), 2.0));
    float enable_gamut_compress = step(0.5, mod(floor(flags * 0.25), 2.0));

    // 5. Soft gamut compression for wide-gamut content mapped to a narrower gamut (e.g. HDR -> SDR).
    if (enable_gamut_compress > 0.5) {
        nits = cm_soft_gamut_compress(nits, target_luma);
    } else {
        nits = max(nits, vec3(0.0));
    }

    // 6. Perceptual Oklab saturation boost/reduction for SDR content when configured.
    if (is_hdr < 0.5 && abs(sdr_sat - 1.0) > 1e-3) {
        float norm = max(src_lum.w, 1.0);
        vec3 lab = cm_rgb_to_oklab(nits / norm, target_to_lms);
        lab.yz *= sdr_sat;
        nits = max(cm_oklab_to_rgb(lab, lms_to_target) * norm, vec3(0.0));
    }

    // 7. BT.2390 EETF + Oklab hue-preserving highlight desaturation (ONLY when src_peak > dst_peak).
    if (enable_tonemap > 0.5) {
        float y = max(dot(nits, target_luma), 0.0);
        if (y > 1e-6) {
            float y_mapped = cm_bt2390_eetf(y, src_lum.x, src_lum.y, dst_min, dst_max);
            float scale = y_mapped / y;
            vec3 scaled = nits * scale;

            // Smooth highlight chroma roll-off in Oklab when compressing bright saturated highlights
            // so intense reds/blues don't hue-shift or clip harshly to primaries.
            if (scale < 0.999) {
                float norm = max(dst_max, 1.0);
                vec3 lab = cm_rgb_to_oklab(scaled / norm, target_to_lms);
                float desat = mix(1.0, clamp(scale, 0.35, 1.0), 0.5);
                lab.yz *= desat;
                scaled = cm_oklab_to_rgb(lab, lms_to_target) * norm;
            }
            nits = cm_soft_gamut_compress(scaled, target_luma);
        }
    }

    // 8. Normalize into linear scene units (1.0 = scene_white_nits) and premultiply optically.
    float scene_white = max(src_lum.w, 1.0);
    vec3 scene_rgb = max(nits / scene_white, vec3(0.0));
    return vec4(scene_rgb * a, a);
}
