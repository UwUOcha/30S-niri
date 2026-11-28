#version 100

//_DEFINES_

#if defined(EXTERNAL)
#extension GL_OES_EGL_image_external : require
#endif

precision highp float;
#if defined(EXTERNAL)
uniform samplerExternalOES tex;
#else
uniform sampler2D tex;
#endif

uniform float alpha;
varying vec2 v_coords;

#if defined(DEBUG_FLAGS)
uniform float tint;
#endif

// Output Finalize uniforms: linear FP16 scene (1.0 = scene_white_nits) -> wire PQ / SDR + TPDF dither.
uniform float fin_dst_tf;
uniform float fin_scene_white_nits;
uniform float fin_dst_max_nits;
uniform float fin_dither_step;
uniform vec3 fin_white_balance;
uniform float fin_frame_index;

vec3 cm_safe_pow3(vec3 v, float p);
vec3 cm_pq_oetf(vec3 nits);
vec3 cm_srgb_oetf(vec3 v);

float fin_ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

vec3 fin_tpdf_dither(vec2 coord, float frame_idx, float step_size) {
    vec2 base = coord + vec2(frame_idx * 5.588238, frame_idx * 17.1319);
    float n0 = fin_ign(base);
    float n1 = fin_ign(base + vec2(47.0, 17.0));
    float n2 = fin_ign(base + vec2(13.0, 59.0));
    float n3 = fin_ign(base + vec2(83.0, 29.0));
    return vec3(n0 - n1, n1 - n2, n2 - n3) * step_size;
}

void main() {
    vec4 scene = texture2D(tex, v_coords);
    float a = clamp(scene.a, 0.0, 1.0);
    // Unpremultiply linear optical RGB before applying the non-linear OETF so semi-transparent
    // captures (window screenshots, alpha screencasts) preserve valid premultiplied alpha.
    vec3 lin = a > 1e-5 ? max(scene.rgb / a, vec3(0.0)) * fin_white_balance : vec3(0.0);

    vec3 encoded;
    if (abs(fin_dst_tf - 3.0) < 0.5) {
        // SMPTE ST 2084 PQ wire encoding (clamped to panel peak nits).
        vec3 nits = clamp(lin * fin_scene_white_nits, vec3(0.0), vec3(fin_dst_max_nits));
        encoded = cm_pq_oetf(nits);
    } else if (abs(fin_dst_tf - 5.0) < 0.5) {
        // IEC 61966-2-1 two-piece sRGB OETF.
        encoded = cm_srgb_oetf(clamp(lin, vec3(0.0), vec3(1.0)));
    } else {
        // Pure gamma 2.2 OETF.
        encoded = cm_safe_pow3(clamp(lin, vec3(0.0), vec3(1.0)), 1.0 / 2.2);
    }

    if (fin_dither_step > 0.0) {
        vec3 dither = fin_tpdf_dither(gl_FragCoord.xy, fin_frame_index, fin_dither_step);
        // Pure black (0.0) MUST stay exact code 0 so OLED pixels remain completely off.
        vec3 non_black = step(vec3(1e-6), encoded);
        encoded = clamp(encoded + dither * non_black, vec3(0.0), vec3(1.0));
    }

    vec4 out_color = vec4(encoded * a, a) * alpha;

#if defined(DEBUG_FLAGS)
    if (tint == 1.0)
        out_color = vec4(0.0, 0.2, 0.0, 0.2) + out_color * 0.8;
#endif

    gl_FragColor = out_color;
}
