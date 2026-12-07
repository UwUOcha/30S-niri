// Shared GLSL ES 1.00 SDR/UI linear-scene conversion helpers matching `OutputColorState`.

float niri_ui_safe_pow(float x, float p) {
    return x > 0.0 ? pow(x, p) : 0.0;
}

vec3 niri_ui_safe_pow3(vec3 v, float p) {
    return vec3(
        niri_ui_safe_pow(v.x, p),
        niri_ui_safe_pow(v.y, p),
        niri_ui_safe_pow(v.z, p)
    );
}

vec3 niri_ui_signed_cbrt3(vec3 v) {
    return sign(v) * niri_ui_safe_pow3(abs(v), 1.0 / 3.0);
}

float niri_ui_srgb_eotf_1(float c) {
    return c <= 0.04045 ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4);
}

vec3 niri_ui_srgb_eotf(vec3 v) {
    return vec3(
        niri_ui_srgb_eotf_1(v.x),
        niri_ui_srgb_eotf_1(v.y),
        niri_ui_srgb_eotf_1(v.z)
    );
}

float niri_ui_srgb_oetf_1(float v) {
    float c = clamp(v, 0.0, 1.0);
    return c <= 0.0031308 ? (c * 12.92) : (1.055 * pow(c, 1.0 / 2.4) - 0.055);
}

vec3 niri_ui_srgb_oetf(vec3 v) {
    return vec3(
        niri_ui_srgb_oetf_1(v.x),
        niri_ui_srgb_oetf_1(v.y),
        niri_ui_srgb_oetf_1(v.z)
    );
}

// Column-major linear sRGB <-> Oklab matrices (Ottosson).
const mat3 NIRI_UI_SRGB_TO_LMS = mat3(
    vec3(0.4122214708, 0.2119034982, 0.0883024619),
    vec3(0.5363325363, 0.6806995451, 0.2817188376),
    vec3(0.0514459929, 0.1073969566, 0.6299787005)
);
const mat3 NIRI_UI_LMS_TO_SRGB = mat3(
    vec3(4.0767416621, -1.2684380046, -0.0041960863),
    vec3(-3.3077115913, 2.6097574011, -0.7034186147),
    vec3(0.2309699292, -0.3413193965, 1.7076147010)
);
const mat3 NIRI_UI_OKLAB_M2 = mat3(
    vec3(0.2104542553, 1.9779984951, 0.0259040371),
    vec3(0.7936177850, -2.4285922050, 0.7827717662),
    vec3(-0.0040720468, 0.4505937099, -0.8086757660)
);
const mat3 NIRI_UI_OKLAB_M2_INV = mat3(
    vec3(1.0, 1.0, 1.0),
    vec3(0.3963377774, -0.1055613458, -0.0894841775),
    vec3(0.2158037573, -0.0638541728, -1.2914855480)
);

// Converts unpremultiplied sRGB electrical RGB [0, 1] into linear FP16 target primaries
// matching `OutputColorState::srgb_color_to_linear_scene`.
// `sdr_params = vec4(sdr_eotf, sdr_min_scale, sdr_saturation, 0.0)`.
vec3 niri_ui_sdr_to_linear_scene(vec3 unpremul, mat3 srgb_to_target, vec4 sdr_params) {
    vec3 c = clamp(unpremul, 0.0, 1.0);
    vec3 lin = sdr_params.x > 0.5 ? niri_ui_srgb_eotf(c) : niri_ui_safe_pow3(c, 2.2);

    if (sdr_params.y > 0.0) {
        lin = lin * (1.0 - sdr_params.y) + vec3(sdr_params.y);
    }

    if (abs(sdr_params.z - 1.0) > 1e-3) {
        vec3 lms = NIRI_UI_SRGB_TO_LMS * lin;
        vec3 lab = NIRI_UI_OKLAB_M2 * niri_ui_signed_cbrt3(lms);
        lab.yz *= sdr_params.z;
        vec3 lms_p = NIRI_UI_OKLAB_M2_INV * lab;
        lin = NIRI_UI_LMS_TO_SRGB * (lms_p * lms_p * lms_p);
    }

    return max(srgb_to_target * lin, vec3(0.0));
}

// Encodes unpremultiplied linear optical RGB [0, 1] into SDR electrical RGB using `sdr_eotf`.
vec3 niri_ui_linear_to_sdr(vec3 lin, float sdr_eotf) {
    vec3 c = clamp(lin, 0.0, 1.0);
    return sdr_eotf > 0.5 ? niri_ui_srgb_oetf(c) : niri_ui_safe_pow3(c, 1.0 / 2.2);
}
