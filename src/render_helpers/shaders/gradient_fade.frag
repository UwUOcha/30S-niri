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

// x is left edge, y is right edge of the gradient.
uniform vec2 cutoff;
uniform float niri_linear_output;
uniform mat3 niri_srgb_to_target;

void main() {
    // Sample the texture.
    vec4 color = texture2D(tex, v_coords);
#if defined(NO_ALPHA)
    color = vec4(color.rgb, 1.0);
#endif

    if (niri_linear_output > 0.5 && color.a > 0.0) {
        vec3 unpremul = clamp(color.rgb / color.a, 0.0, 1.0);
        vec3 lin = vec3(
            unpremul.r > 0.0 ? pow(unpremul.r, 2.2) : 0.0,
            unpremul.g > 0.0 ? pow(unpremul.g, 2.2) : 0.0,
            unpremul.b > 0.0 ? pow(unpremul.b, 2.2) : 0.0
        );
        color.rgb = max(niri_srgb_to_target * lin, vec3(0.0)) * color.a;
    }

    if (cutoff.x < cutoff.y) {
        float fade = clamp((cutoff.y - v_coords.x) / (cutoff.y - cutoff.x), 0.0, 1.0);
        color = color * fade;
    }

    // Apply final alpha and tint.
    color = color * alpha;

#if defined(DEBUG_FLAGS)
    if (tint == 1.0)
        color = vec4(0.0, 0.2, 0.0, 0.2) + color * 0.8;
#endif

    gl_FragColor = color;
}
