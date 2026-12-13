#version 330 core
out vec4 FragColor;

in vec3 FragPos;
in vec3 Normal;
in vec2 TexCoord;

uniform sampler2D diffuseMap;
uniform sampler2D specularMap;
uniform vec3 lightPos;
uniform vec3 lightColor;
uniform vec3 shipLightPos;
uniform vec3 shipLightColor;
uniform vec3 viewPos;
uniform vec3 uTint;
uniform float uEmissive;
uniform float uShininess;
uniform float uHitFlash;

void main()
{
    vec3 albedo = texture(diffuseMap, TexCoord).rgb * uTint;
    vec3 specSample = texture(specularMap, TexCoord).rgb;
    vec3 norm = normalize(Normal);
    vec3 viewDir = normalize(viewPos - FragPos);

    // 1. Ambient base
    vec3 ambient = 0.24 * albedo;

    // 2. Central Star Point Light (Blinn-Phong)
    vec3 toStar = lightPos - FragPos;
    float starDist = length(toStar);
    vec3 starDir = toStar / max(starDist, 0.0001);
    float starAtten = 1.0 / (1.0 + 0.010 * starDist + 0.0006 * starDist * starDist);

    float diffStar = max(dot(norm, starDir), 0.0);
    vec3 halfStar = normalize(starDir + viewDir);
    float specStar = pow(max(dot(norm, halfStar), 0.0), uShininess);

    vec3 starDiffuse = diffStar * lightColor * albedo * (1.45 * starAtten + 0.25);
    vec3 starSpec = specStar * lightColor * specSample * (1.15 * starAtten + 0.15);

    // 3. Secondary Ship / Thruster Accent Light for crisp close-up detail
    vec3 toShip = shipLightPos - FragPos;
    float shipDist = length(toShip);
    vec3 shipDir = toShip / max(shipDist, 0.0001);
    float shipAtten = 1.0 / (1.0 + 0.035 * shipDist + 0.008 * shipDist * shipDist);
    float diffShip = max(dot(norm, shipDir), 0.0);
    vec3 shipFill = diffShip * shipLightColor * albedo * 0.75 * shipAtten;

    // 4. Deep-space atmospheric depth fog
    float viewDist = length(viewPos - FragPos);
    float fogFactor = clamp((viewDist - 42.0) / 95.0, 0.0, 1.0);
    vec3 spaceFog = vec3(0.018, 0.026, 0.065);

    vec3 color = ambient + starDiffuse + starSpec + shipFill + albedo * uEmissive;
    color = mix(color, vec3(1.0, 0.22, 0.25), clamp(uHitFlash, 0.0, 0.85));
    color = mix(color, spaceFog, fogFactor);

    FragColor = vec4(color, 1.0);
}