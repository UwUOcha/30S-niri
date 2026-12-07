
vec3 niri_ui_sdr_to_linear_scene(vec3 unpremul, mat3 srgb_to_target, vec4 sdr_params);
vec3 niri_ui_linear_to_sdr(vec3 lin, float sdr_eotf);

void main() {
    vec3 coords_geo = niri_input_to_geo * vec3(niri_v_coords, 1.0);
    vec3 size_geo = vec3(niri_geo_size, 1.0);

    vec4 color = close_color(coords_geo, size_geo);

    color = color * niri_alpha;

    if (color.a > 0.0) {
        if (niri_linear_input < 0.5 && niri_linear_output > 0.5) {
            vec3 unpremul = clamp(color.rgb / color.a, 0.0, 1.0);
            color.rgb = niri_ui_sdr_to_linear_scene(unpremul, niri_srgb_to_target, niri_sdr_params) * color.a;
        } else if (niri_linear_input > 0.5 && niri_linear_output < 0.5) {
            vec3 unpremul = max(color.rgb / color.a, vec3(0.0));
            float fallback_eotf = niri_linear_input > 1.5 ? 1.0 : 0.0;
            color.rgb = niri_ui_linear_to_sdr(unpremul, fallback_eotf) * color.a;
        }
    }

#if defined(DEBUG_FLAGS)
    if (niri_tint == 1.0)
        color = vec4(0.0, 0.2, 0.0, 0.2) + color * 0.8;
#endif

    gl_FragColor = color;
}
