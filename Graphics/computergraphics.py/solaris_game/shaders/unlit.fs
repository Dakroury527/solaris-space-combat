#version 330 core
out vec4 FragColor;

in vec3 vLocalPos;
in vec3 vWorldPos;

uniform vec4 uColor;
uniform float uTime;
uniform int uMode; // 0 = solid/emissive, 1 = star core, 2 = sky dome & aurora, 3 = twinkling star/crystal, 4 = shield dome

void main()
{
    if (uMode == 2)
    {
        vec3 dir = normalize(vLocalPos);
        float h = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
        float swirl = sin(dir.x * 5.0 + uTime * 0.25) * cos(dir.z * 5.0 - uTime * 0.2);
        float bandWave = sin(dir.y * 11.0 - dir.x * 3.5 + uTime * 0.35);

        vec3 deepSpace = vec3(0.015, 0.015, 0.055);
        vec3 midNebula = mix(vec3(0.09, 0.03, 0.20), uColor.rgb * 0.48, 0.68);
        vec3 horizonGlow = mix(vec3(0.06, 0.16, 0.28), uColor.rgb * 0.62, 0.55);

        vec3 col = mix(horizonGlow, midNebula, smoothstep(0.12, 0.62, h));
        col = mix(col, deepSpace, smoothstep(0.58, 1.0, h));
        col += uColor.rgb * (0.10 * swirl + 0.04 * bandWave + 0.05);

        float ribbonCoord = dir.y * 7.5 + sin(dir.x * 4.5 + uTime * 0.55) * 1.35 + cos(dir.z * 4.0 - uTime * 0.4) * 0.85;
        float ribbonMask = exp(-pow(ribbonCoord, 2.0) * 6.5);
        float waveColorMix = 0.5 + 0.5 * sin(dir.x * 3.0 + dir.z * 3.0 + uTime * 0.8);
        vec3 auroraA = mix(vec3(0.18, 0.96, 0.78), uColor.rgb, 0.35);
        vec3 auroraB = vec3(0.96, 0.35, 0.88);
        vec3 auroraC = vec3(0.28, 0.72, 1.00);
        vec3 auroraCol = mix(mix(auroraA, auroraC, waveColorMix), auroraB, 0.5 + 0.5 * cos(uTime * 0.6 + dir.y * 4.0));
        col += auroraCol * ribbonMask * 0.64;

        FragColor = vec4(col, 1.0);
    }
    else if (uMode == 1)
    {
        float pulse = 0.88 + 0.12 * sin(uTime * 4.2 + vLocalPos.x * 6.0 + vLocalPos.y * 5.0);
        float radial = clamp(length(vLocalPos), 0.0, 1.2);
        vec3 hotCore = mix(vec3(1.0, 0.98, 0.88), uColor.rgb, clamp(radial * 0.75, 0.0, 1.0));
        FragColor = vec4(hotCore * pulse * 1.24, uColor.a);
    }
    else if (uMode == 3)
    {
        float twinkle = 0.76 + 0.24 * sin(uTime * 5.5 + vWorldPos.x * 1.7 + vWorldPos.z * 1.9);
        FragColor = vec4(uColor.rgb * twinkle, uColor.a);
    }
    else if (uMode == 4)
    {
        vec3 n = normalize(vLocalPos);
        float hexGrid = abs(sin(n.x * 18.0 + uTime * 2.0) * cos(n.y * 18.0 - uTime * 1.5));
        float rim = smoothstep(0.25, 0.95, 1.0 - abs(n.z));
        float alpha = uColor.a * (0.35 + 0.45 * rim + 0.20 * step(0.85, hexGrid));
        FragColor = vec4(uColor.rgb * 1.25, clamp(alpha, 0.0, 0.75));
    }
    else
    {
        FragColor = uColor;
    }
}