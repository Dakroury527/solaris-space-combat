import ctypes
from pathlib import Path
import numpy as np
from OpenGL.GL import *

try:
    from PIL import Image
except ImportError:
    Image = None


class Mesh:
    def __init__(self, vertices_np: np.ndarray):
        self.vertex_count = len(vertices_np) // 8
        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)

        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, vertices_np.nbytes, vertices_np, GL_STATIC_DRAW)

        stride = 8 * vertices_np.itemsize
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)

        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(3 * vertices_np.itemsize))
        glEnableVertexAttribArray(1)

        glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(6 * vertices_np.itemsize))
        glEnableVertexAttribArray(2)

        glBindVertexArray(0)

    def draw(self):
        glBindVertexArray(self.vao)
        glDrawArrays(GL_TRIANGLES, 0, self.vertex_count)
        glBindVertexArray(0)

    def destroy(self):
        glDeleteVertexArrays(1, [self.vao])
        glDeleteBuffers(1, [self.vbo])


def compile_program(vs_path: Path, fs_path: Path) -> int:
    vs_src = vs_path.read_text(encoding="utf-8")
    fs_src = fs_path.read_text(encoding="utf-8")

    vs = glCreateShader(GL_VERTEX_SHADER)
    glShaderSource(vs, vs_src)
    glCompileShader(vs)
    if not glGetShaderiv(vs, GL_COMPILE_STATUS):
        raise RuntimeError(f"Vertex shader error:\n{glGetShaderInfoLog(vs).decode()}")

    fs = glCreateShader(GL_FRAGMENT_SHADER)
    glShaderSource(fs, fs_src)
    glCompileShader(fs)
    if not glGetShaderiv(fs, GL_COMPILE_STATUS):
        raise RuntimeError(f"Fragment shader error:\n{glGetShaderInfoLog(fs).decode()}")

    prog = glCreateProgram()
    glAttachShader(prog, vs)
    glAttachShader(prog, fs)
    glLinkProgram(prog)
    if not glGetProgramiv(prog, GL_LINK_STATUS):
        raise RuntimeError(f"Shader link error:\n{glGetProgramInfoLog(prog).decode()}")

    glDeleteShader(vs)
    glDeleteShader(fs)
    return prog


def _create_fallback_texture(is_specular: bool = False) -> int:
    size = 64
    data = np.zeros((size, size, 4), dtype=np.uint8)
    for y in range(size):
        for x in range(size):
            border = (x < 3 or x >= size - 3 or y < 3 or y >= size - 3)
            checker = ((x // 8) + (y // 8)) % 2 == 0
            if is_specular:
                val = 240 if border else (150 if checker else 75)
                data[y, x] = [val, val, val, 255]
            else:
                if border:
                    data[y, x] = [220, 240, 255, 255]
                elif checker:
                    data[y, x] = [145, 160, 185, 255]
                else:
                    data[y, x] = [100, 115, 140, 255]

    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, size, size, 0, GL_RGBA, GL_UNSIGNED_BYTE, data)
    glGenerateMipmap(GL_TEXTURE_2D)
    glBindTexture(GL_TEXTURE_2D, 0)
    return tex


def load_texture_2d(path: Path, is_specular: bool = False) -> int:
    if Image is None or not path.exists():
        return _create_fallback_texture(is_specular=is_specular)

    img = Image.open(path).transpose(Image.FLIP_TOP_BOTTOM).convert("RGBA")
    raw = np.array(img, dtype=np.uint8)
    w, h = img.size

    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, raw)
    glGenerateMipmap(GL_TEXTURE_2D)
    glBindTexture(GL_TEXTURE_2D, 0)
    return tex


def create_cube_mesh() -> Mesh:
    verts = np.array([
        # Back (-Z)
        -0.5, -0.5, -0.5,  0.0,  0.0, -1.0,  0.0, 0.0,
         0.5,  0.5, -0.5,  0.0,  0.0, -1.0,  1.0, 1.0,
         0.5, -0.5, -0.5,  0.0,  0.0, -1.0,  1.0, 0.0,
         0.5,  0.5, -0.5,  0.0,  0.0, -1.0,  1.0, 1.0,
        -0.5, -0.5, -0.5,  0.0,  0.0, -1.0,  0.0, 0.0,
        -0.5,  0.5, -0.5,  0.0,  0.0, -1.0,  0.0, 1.0,
        # Front (+Z)
        -0.5, -0.5,  0.5,  0.0,  0.0,  1.0,  0.0, 0.0,
         0.5, -0.5,  0.5,  0.0,  0.0,  1.0,  1.0, 0.0,
         0.5,  0.5,  0.5,  0.0,  0.0,  1.0,  1.0, 1.0,
         0.5,  0.5,  0.5,  0.0,  0.0,  1.0,  1.0, 1.0,
        -0.5,  0.5,  0.5,  0.0,  0.0,  1.0,  0.0, 1.0,
        -0.5, -0.5,  0.5,  0.0,  0.0,  1.0,  0.0, 0.0,
        # Left (-X)
        -0.5,  0.5,  0.5, -1.0,  0.0,  0.0,  1.0, 0.0,
        -0.5,  0.5, -0.5, -1.0,  0.0,  0.0,  1.0, 1.0,
        -0.5, -0.5, -0.5, -1.0,  0.0,  0.0,  0.0, 1.0,
        -0.5, -0.5, -0.5, -1.0,  0.0,  0.0,  0.0, 1.0,
        -0.5, -0.5,  0.5, -1.0,  0.0,  0.0,  0.0, 0.0,
        -0.5,  0.5,  0.5, -1.0,  0.0,  0.0,  1.0, 0.0,
        # Right (+X)
         0.5,  0.5,  0.5,  1.0,  0.0,  0.0,  1.0, 0.0,
         0.5, -0.5, -0.5,  1.0,  0.0,  0.0,  0.0, 1.0,
         0.5,  0.5, -0.5,  1.0,  0.0,  0.0,  1.0, 1.0,
         0.5, -0.5, -0.5,  1.0,  0.0,  0.0,  0.0, 1.0,
         0.5,  0.5,  0.5,  1.0,  0.0,  0.0,  1.0, 0.0,
         0.5, -0.5,  0.5,  1.0,  0.0,  0.0,  0.0, 0.0,
        # Bottom (-Y)
        -0.5, -0.5, -0.5,  0.0, -1.0,  0.0,  0.0, 1.0,
         0.5, -0.5, -0.5,  0.0, -1.0,  0.0,  1.0, 1.0,
         0.5, -0.5,  0.5,  0.0, -1.0,  0.0,  1.0, 0.0,
         0.5, -0.5,  0.5,  0.0, -1.0,  0.0,  1.0, 0.0,
        -0.5, -0.5,  0.5,  0.0, -1.0,  0.0,  0.0, 0.0,
        -0.5, -0.5, -0.5,  0.0, -1.0,  0.0,  0.0, 1.0,
        # Top (+Y)
        -0.5,  0.5, -0.5,  0.0,  1.0,  0.0,  0.0, 1.0,
         0.5,  0.5,  0.5,  0.0,  1.0,  0.0,  1.0, 0.0,
         0.5,  0.5, -0.5,  0.0,  1.0,  0.0,  1.0, 1.0,
         0.5,  0.5,  0.5,  0.0,  1.0,  0.0,  1.0, 0.0,
        -0.5,  0.5, -0.5,  0.0,  1.0,  0.0,  0.0, 1.0,
        -0.5,  0.5,  0.5,  0.0,  1.0,  0.0,  0.0, 0.0,
    ], dtype=np.float32)
    return Mesh(verts)


def create_sphere_mesh(radius: float = 0.5, sectors: int = 24, stacks: int = 16) -> Mesh:
    out = []
    for i in range(stacks):
        phi0 = np.pi * (i / stacks) - np.pi * 0.5
        phi1 = np.pi * ((i + 1) / stacks) - np.pi * 0.5
        y0, r0 = np.sin(phi0), np.cos(phi0)
        y1, r1 = np.sin(phi1), np.cos(phi1)
        v0, v1 = i / stacks, (i + 1) / stacks

        for j in range(sectors):
            th0 = 2.0 * np.pi * (j / sectors)
            th1 = 2.0 * np.pi * ((j + 1) / sectors)
            u0, u1 = j / sectors, (j + 1) / sectors

            p00 = (r0 * np.cos(th0), y0, r0 * np.sin(th0))
            p10 = (r0 * np.cos(th1), y0, r0 * np.sin(th1))
            p11 = (r1 * np.cos(th1), y1, r1 * np.sin(th1))
            p01 = (r1 * np.cos(th0), y1, r1 * np.sin(th0))

            for p, u, v in [(p00, u0, v0), (p10, u1, v0), (p11, u1, v1), (p00, u0, v0), (p11, u1, v1), (p01, u0, v1)]:
                out.extend([p[0] * radius, p[1] * radius, p[2] * radius, p[0], p[1], p[2], u, v])

    return Mesh(np.array(out, dtype=np.float32))


def create_crystal_mesh(radius: float = 0.65) -> Mesh:
    top = np.array([0.0, radius * 1.35, 0.0], dtype=np.float32)
    bot = np.array([0.0, -radius * 1.35, 0.0], dtype=np.float32)
    ring = [
        np.array([radius * np.cos(k * np.pi * 0.5), 0.0, radius * np.sin(k * np.pi * 0.5)], dtype=np.float32)
        for k in range(4)
    ]
    out = []
    for k in range(4):
        a = ring[k]
        b = ring[(k + 1) % 4]
        n_top = np.cross(b - top, a - top)
        n_top = n_top / max(np.linalg.norm(n_top), 1e-6)
        for p, uv in [(top, (0.5, 1.0)), (a, (0.0, 0.0)), (b, (1.0, 0.0))]:
            out.extend([p[0], p[1], p[2], n_top[0], n_top[1], n_top[2], uv[0], uv[1]])

        n_bot = np.cross(a - bot, b - bot)
        n_bot = n_bot / max(np.linalg.norm(n_bot), 1e-6)
        for p, uv in [(bot, (0.5, 0.0)), (b, (1.0, 1.0)), (a, (0.0, 1.0))]:
            out.extend([p[0], p[1], p[2], n_bot[0], n_bot[1], n_bot[2], uv[0], uv[1]])

    return Mesh(np.array(out, dtype=np.float32))


def create_torus_mesh(major_r: float = 1.0, minor_r: float = 0.24, seg_u: int = 32, seg_v: int = 16) -> Mesh:
    out = []
    for i in range(seg_u):
        u0 = 2.0 * np.pi * i / seg_u
        u1 = 2.0 * np.pi * (i + 1) / seg_u
        for j in range(seg_v):
            v0 = 2.0 * np.pi * j / seg_v
            v1 = 2.0 * np.pi * (j + 1) / seg_v

            quad = []
            for u, v in [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]:
                cx, cz = np.cos(u), np.sin(u)
                r = major_r + minor_r * np.cos(v)
                px, py, pz = r * cx, minor_r * np.sin(v), r * cz
                nx, ny, nz = np.cos(v) * cx, np.sin(v), np.cos(v) * cz
                tu, tv = u / (2.0 * np.pi), v / (2.0 * np.pi)
                quad.append((px, py, pz, nx, ny, nz, tu, tv))

            for idx in [0, 1, 2, 0, 2, 3]:
                out.extend(quad[idx])

    return Mesh(np.array(out, dtype=np.float32))


def load_obj_or_torus(obj_path: Path) -> Mesh:
    if not obj_path.exists():
        return create_torus_mesh()

    positions = []
    normals = []
    uvs = []
    out = []

    for line in obj_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] == "v" and len(parts) >= 4:
            positions.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif parts[0] == "vn" and len(parts) >= 4:
            normals.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif parts[0] == "vt" and len(parts) >= 3:
            uvs.append((float(parts[1]), float(parts[2])))
        elif parts[0] == "f" and len(parts) >= 4:
            face_verts = []
            for token in parts[1:]:
                vals = token.split("/")
                vi = int(vals[0]) - 1
                ti = int(vals[1]) - 1 if len(vals) > 1 and vals[1] else -1
                ni = int(vals[2]) - 1 if len(vals) > 2 and vals[2] else -1
                p = positions[vi]
                t = uvs[ti] if 0 <= ti < len(uvs) else (0.0, 0.0)
                n = normals[ni] if 0 <= ni < len(normals) else (0.0, 1.0, 0.0)
                face_verts.append((*p, *n, *t))
            for k in range(1, len(face_verts) - 1):
                out.extend(face_verts[0])
                out.extend(face_verts[k])
                out.extend(face_verts[k + 1])

    if not out:
        return create_torus_mesh()

    arr = np.array(out, dtype=np.float32)
    pts = arr.reshape(-1, 8)[:, :3]
    center = pts.mean(axis=0)
    pts -= center
    max_extent = np.max(np.abs(pts))
    if max_extent > 0:
        pts /= max_extent
    arr.reshape(-1, 8)[:, :3] = pts
    return Mesh(arr)