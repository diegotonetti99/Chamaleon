// The preview: one pass from the decoded frame to the window. For each pixel of the picture: its direction in the
// world, the position in the source (the two lenses, or an equirectangular frame), and the colour.
//
// Directions have x to the right, y up and z forward, as in reframe.rs.

in vec2 at; // 0..1 from the top left corner of the picture.
out vec4 colour;

uniform sampler2D luma;
uniform sampler2D chroma;
// For each direction in the camera: the position in the two lenses (xy: lens 0, zw: lens 1), and the weight of lens 0.
uniform sampler2D lens_map;
uniform sampler2D lens_weight;

uniform bool flat_view;
// The columns: right and up, scaled to the edges of the picture, and forward.
uniform mat3 view;
// The natural part of the projection and the edge of the picture, as in reframe.rs.
uniform vec2 panini;
uniform bool lenses;
// World to camera.
uniform mat3 rotation;
uniform bool full_range;

const float PI = 3.14159265358979;

// Red and green of the chroma texture are Cb and Cr.
vec3 ycc(vec2 position, vec2 chroma_shift) {
    return vec3(texture(luma, position).r, texture(chroma, position + chroma_shift).rg);
}

// The filter of the hardware cannot do this format on all computers.
vec4 lens_positions(vec2 p) {
    ivec2 size = textureSize(lens_map, 0);
    vec2 q = p * vec2(size) - 0.5;
    ivec2 i = ivec2(floor(q));
    vec2 f = q - vec2(i);
    ivec2 x = (ivec2(i.x, i.x + 1) + size.x) % size.x;
    ivec2 y = clamp(ivec2(i.y, i.y + 1), 0, size.y - 1);
    vec4 top = mix(texelFetch(lens_map, ivec2(x.x, y.x), 0), texelFetch(lens_map, ivec2(x.y, y.x), 0), f.x);
    vec4 bottom = mix(texelFetch(lens_map, ivec2(x.x, y.y), 0), texelFetch(lens_map, ivec2(x.y, y.y), 0), f.x);
    return mix(top, bottom, f.y);
}

vec2 equirectangular(vec3 d) {
    return vec2(atan(d.x, d.z) / (2.0 * PI) + 0.5, acos(clamp(d.y, -1.0, 1.0)) / PI);
}

// Lens `l` (0: the upper half of the texture).
vec3 lens_colour(vec2 p, float l) {
    vec2 half_pixel = 1.0 / vec2(textureSize(chroma, 0));
    // Not over the border between the two lenses.
    p.y = clamp(p.y, half_pixel.y * 2.0, 1.0 - half_pixel.y * 2.0);
    // Chroma samples are on the left luma column.
    return ycc(vec2(p.x, (p.y + l) / 2.0), vec2(half_pixel.x / 4.0, 0.0));
}

void main() {
    vec3 d;
    if (flat_view) {
        vec2 p = vec2(at.x * 2.0 - 1.0, 1.0 - at.y * 2.0);
        float n = panini.x;
        float k = p.x * p.x * panini.y * panini.y;
        float c = (sqrt(1.0 + k * (1.0 - n * n)) - k * n) / (1.0 + k);
        d = normalize(view * vec3(p * (n + c) / (n + 1.0), c));
    } else {
        float longitude = (at.x - 0.5) * 2.0 * PI;
        float polar = at.y * PI;
        d = vec3(sin(polar) * sin(longitude), cos(polar), sin(polar) * cos(longitude));
    }
    vec3 c;
    if (lenses) {
        // The z axis of the stitch library points back.
        vec3 camera = rotation * vec3(d.xy, -d.z);
        vec2 p = equirectangular(vec3(camera.xy, -camera.z));
        vec4 position = lens_positions(p);
        float weight = texture(lens_weight, p).r;
        c = mix(lens_colour(position.zw, 1.0), lens_colour(position.xy, 0.0), weight);
    } else {
        c = ycc(equirectangular(d), vec2(0.25 / float(textureSize(chroma, 0).x), 0.0));
    }
    float y = c.x;
    vec2 cbcr = c.yz - 128.0 / 255.0;
    if (!full_range) {
        y = (y - 16.0 / 255.0) * 255.0 / 219.0;
        cbcr *= 255.0 / 224.0;
    }
    // BT.709
    colour = vec4(y + 1.5748 * cbcr.y, y - 0.1873 * cbcr.x - 0.4681 * cbcr.y, y + 1.8556 * cbcr.x, 1.0);
}
