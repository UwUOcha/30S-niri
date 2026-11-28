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

uniform float niri_scale;
uniform vec2 geo_size;
uniform vec4 corner_radius;
uniform mat3 input_to_geo;

uniform float cm_src_tf;
uniform float cm_src_tf_power;
uniform float cm_alpha_mode;
uniform float cm_limited_range;
uniform mat3 cm_gamut_matrix;
uniform mat3 cm_target_to_lms;
uniform mat3 cm_lms_to_target;
uniform vec3 cm_target_luma;
uniform vec3 cm_src_luma;
uniform vec4 cm_src_lum;
uniform vec4 cm_dst_params;

float niri_rounding_alpha(vec2 coords, vec2 size, vec4 corner_radius);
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
);

void main() {
    vec3 coords_geo = input_to_geo * vec3(v_coords, 1.0);

    vec4 color = texture2D(tex, v_coords);
#if defined(NO_ALPHA)
    color = vec4(color.rgb, 1.0);
#endif

    color = cm_surface_to_linear_scene(
        color,
        cm_src_tf,
        cm_src_tf_power,
        cm_alpha_mode,
        cm_limited_range,
        cm_gamut_matrix,
        cm_target_to_lms,
        cm_lms_to_target,
        cm_target_luma,
        cm_src_luma,
        cm_src_lum,
        cm_dst_params
    );

    if (coords_geo.x < 0.0 || 1.0 < coords_geo.x || coords_geo.y < 0.0 || 1.0 < coords_geo.y) {
        color = vec4(0.0);
    } else {
        color = color * niri_rounding_alpha(coords_geo.xy * geo_size, geo_size, corner_radius);
    }

    color = color * alpha;

#if defined(DEBUG_FLAGS)
    if (tint == 1.0)
        color = vec4(0.0, 0.2, 0.0, 0.2) + color * 0.8;
#endif

    gl_FragColor = color;
}
