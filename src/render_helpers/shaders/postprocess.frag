uniform float noise;
uniform float saturation;
uniform float brightness;
uniform float contrast;
uniform float vibrancy;
uniform float vibrancy_darkness;
uniform float niri_linear_input;
uniform float niri_linear_output;
uniform float niri_sdr_eotf;
uniform vec4 bg_color;

// Sin-less white noise by David Hoskins (MIT License).
// https://www.shadertoy.com/view/4djSRW
float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec3 pp_safe_pow3(vec3 v, float p) {
    return vec3(
        v.x > 0.0 ? pow(v.x, p) : 0.0,
        v.y > 0.0 ? pow(v.y, p) : 0.0,
        v.z > 0.0 ? pow(v.z, p) : 0.0
    );
}

float pp_srgb_oetf_1(float v) {
    float c = clamp(v, 0.0, 1.0);
    return c <= 0.0031308 ? (c * 12.92) : (1.055 * pow(c, 1.0 / 2.4) - 0.055);
}

float pp_srgb_eotf_1(float c) {
    return c <= 0.04045 ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4);
}

vec3 pp_linear_to_perceptual(vec3 v) {
    vec3 c = clamp(v, 0.0, 1.0);
    if (niri_sdr_eotf > 0.5) {
        return vec3(pp_srgb_oetf_1(c.x), pp_srgb_oetf_1(c.y), pp_srgb_oetf_1(c.z));
    }
    return pp_safe_pow3(c, 1.0 / 2.2);
}

vec3 pp_perceptual_to_linear(vec3 v) {
    vec3 c = clamp(v, 0.0, 1.0);
    if (niri_sdr_eotf > 0.5) {
        return vec3(pp_srgb_eotf_1(c.x), pp_srgb_eotf_1(c.y), pp_srgb_eotf_1(c.z));
    }
    return pp_safe_pow3(c, 2.2);
}

vec3 pp_rgb2hsl(vec3 col) {
    float maxc = max(col.r, max(col.g, col.b));
    float minc = min(col.r, min(col.g, col.b));
    float l = 0.5 * (maxc + minc);
    float d = maxc - minc;
    if (d <= 1e-6) {
        return vec3(0.0, 0.0, l);
    }
    float s = l > 0.5
        ? d / max(2.0 - maxc - minc, 1e-6)
        : d / max(maxc + minc, 1e-6);
    float h;
    if (maxc == col.r) {
        h = (col.g - col.b) / d + (col.g < col.b ? 6.0 : 0.0);
    } else if (maxc == col.g) {
        h = (col.b - col.r) / d + 2.0;
    } else {
        h = (col.r - col.g) / d + 4.0;
    }
    h /= 6.0;
    return vec3(h, s, l);
}

float pp_hue2rgb(float p, float q, float t) {
    if (t < 0.0) t += 1.0;
    if (t > 1.0) t -= 1.0;
    if (t < 1.0 / 6.0) return p + (q - p) * 6.0 * t;
    if (t < 0.5) return q;
    if (t < 2.0 / 3.0) return p + (q - p) * (2.0 / 3.0 - t) * 6.0;
    return p;
}

vec3 pp_hsl2rgb(vec3 hsl) {
    float h = hsl.x;
    float s = hsl.y;
    float l = hsl.z;
    if (s <= 1e-6) {
        return vec3(l);
    }
    float q = l < 0.5 ? l * (1.0 + s) : l + s - l * s;
    float p = 2.0 * l - q;
    return vec3(
        pp_hue2rgb(p, q, h + 1.0 / 3.0),
        pp_hue2rgb(p, q, h),
        pp_hue2rgb(p, q, h - 1.0 / 3.0)
    );
}

float pp_double_circle_sigmoid(float x, float a) {
    float eps = 1e-4;
    a = clamp(a, eps, 1.0 - eps);
    x = clamp(x, 0.0, 1.0);
    if (x <= a) {
        return a - sqrt(max(a * a - x * x, 0.0));
    }
    float t = 1.0 - a;
    float dx = x - 1.0;
    return a + sqrt(max(t * t - dx * dx, 0.0));
}

vec3 saturate(vec3 color, float sat) {
    const vec3 w = vec3(0.2126, 0.7152, 0.0722);
    return mix(vec3(dot(color, w)), color, sat);
}

vec4 postprocess(vec4 color) {
    float a = clamp(color.a, 0.0, 1.0);
    bool has_effect = vibrancy > 0.0
        || saturation != 1.0
        || contrast != 1.0
        || brightness != 1.0
        || noise > 0.0;
    bool domain_mismatch = abs(niri_linear_input - niri_linear_output) > 0.5;

    if (a > 1e-5 && (has_effect || domain_mismatch)) {
        vec3 rgb = max(color.rgb / a, vec3(0.0));
        float hdr_gain = 1.0;

        // Convert linear optical RGB into perceptual [0, 1] space while factoring out any HDR
        // headroom (> 1.0) so vibrancy, contrast, brightness, and frosted-glass grain behave
        // identically across non-linear SDR, linear FP16 SDR, and HDR scenes.
        if (niri_linear_input > 0.5) {
            float max_c = max(rgb.r, max(rgb.g, rgb.b));
            hdr_gain = max(max_c, 1.0);
            rgb = pp_linear_to_perceptual(rgb / hdr_gain);
        }

        if (vibrancy > 0.0) {
            vec3 hsl = pp_rgb2hsl(clamp(rgb, 0.0, 1.0));
            if (hsl.y > 1e-4) {
                float luma = sqrt(dot(rgb * rgb, vec3(0.299, 0.587, 0.114)));
                float vd = clamp(vibrancy_darkness, 0.0, 1.0);
                float dark_gate = mix(pp_double_circle_sigmoid(luma, 0.65), 1.0, vd);
                dark_gate *= smoothstep(0.0, 0.05, luma);
                float sat_guard = smoothstep(0.0, 0.08, hsl.y) * (1.0 - hsl.y * 0.45);
                float s_boost = vibrancy * 1.4 * dark_gate * sat_guard;
                hsl.y = clamp(hsl.y + s_boost, 0.0, 1.0);
                hsl.z = clamp(hsl.z + s_boost * 0.06 * (1.0 - hsl.z), 0.0, 1.0);
                rgb = pp_hsl2rgb(hsl);
            }
        }

        if (saturation != 1.0) {
            rgb = clamp(saturate(rgb, saturation), 0.0, 1.0);
        }

        if (contrast != 1.0) {
            rgb = clamp((rgb - 0.5) * contrast + 0.5, 0.0, 1.0);
        }

        if (brightness != 1.0) {
            rgb = clamp(rgb * brightness, 0.0, 1.0);
        }

        if (noise > 0.0) {
            vec2 uv = gl_FragCoord.xy;
            // Pure OLED black stays exact 0.0 so matte glass grain never lifts black pixels.
            vec3 non_black = step(vec3(1e-5), rgb);
            rgb = clamp(rgb + (hash12(uv) - 0.5) * noise * non_black, 0.0, 1.0);
        }

        if (niri_linear_output > 0.5) {
            rgb = pp_perceptual_to_linear(rgb) * hdr_gain;
        }

        color.rgb = rgb * a;
    }

    // Mix bg_color behind the texture (both premultiplied alpha).
    color = color + bg_color * (1.0 - color.a);

    return color;
}
