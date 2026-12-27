#version 430 core

in vec2 vUV;
out vec4 FragColor;

uniform sampler2D uField;
uniform sampler2D uSolid;
uniform float uMaxVal;
uniform vec2 uGridSize;
uniform int uViewMode;
uniform float uGridAlpha;
uniform vec3 uSmokeColor;

void main() {
    float val = texture(uField, vUV).r;
    vec3 bgColor;

    if (uViewMode == 2) {
        float d = clamp(val, 0.0, 1.0);
        vec3 bgDark    = vec3(0.03, 0.04, 0.06);
        vec3 smokeMid  = uSmokeColor * 0.72;
        vec3 smokeHigh = mix(uSmokeColor, vec3(1.0), 0.55);
        bgColor = mix(bgDark, smokeMid, smoothstep(0.0, 0.50, d));
        bgColor = mix(bgColor, smokeHigh, smoothstep(0.45, 1.0, d));
    } else {
        float norm = clamp(val / max(uMaxVal, 1e-6), -1.0, 1.0);
        vec3 zeroColor = vec3(0.08, 0.12, 0.18);
        vec3 posColor  = (uViewMode == 3)
            ? vec3(0.95, 0.42, 0.18)   // CCW vorticity (orange)
            : vec3(0.10, 0.80, 0.42);  // positive P / div (green)
        vec3 negColor  = vec3(0.10, 0.48, 0.95);

        bgColor = (norm >= 0.0)
            ? mix(zeroColor, posColor, norm)
            : mix(zeroColor, negColor, -norm);
    }

    float solidFlag = texture(uSolid, vUV).r;
    if (solidFlag > 0.5) {
        bgColor = vec3(0.42, 0.46, 0.52);
    }

    vec2 cellPos = fract(vUV * uGridSize);
    float lineWidth = 0.04;
    float isLine = step(cellPos.x, lineWidth) + step(1.0 - lineWidth, cellPos.x)
                 + step(cellPos.y, lineWidth) + step(1.0 - lineWidth, cellPos.y);
    isLine = clamp(isLine, 0.0, 1.0);

    vec3 lineColor = vec3(0.24, 0.30, 0.38);
    vec3 finalColor = mix(bgColor, lineColor, isLine * uGridAlpha);

    FragColor = vec4(finalColor, 1.0);
}