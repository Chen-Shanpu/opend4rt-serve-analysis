"""World-space geometry and OpenGL rasterization. Camera-space and image-space use the same projection."""

import moderngl as gl
import numpy as np
from functools import lru_cache
from PIL import Image
from pathlib import Path
from scipy.interpolate import PchipInterpolator
import math
import film as f

A = np.array
W, H = 1920, 1080
X = np.array([1.0, 0, 0])
Y = np.array([0.0, 1, 0])
Z = np.array([0.0, 0, 1])
import os

backend = os.getenv("GL_BACKEND")
ctx = gl.create_standalone_context(
    require=330, **({"backend": backend} if backend else {})
)
ctx.enable(gl.DEPTH_TEST | gl.PROGRAM_POINT_SIZE | gl.BLEND)
ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA
ctx.depth_func = "<="
ms = ctx.framebuffer(
    ctx.renderbuffer((W, H), samples=4), ctx.depth_renderbuffer((W, H), samples=4)
)
out = ctx.simple_framebuffer((W, H), components=3)
prog = ctx.program(
    vertex_shader="""
#version 330
in vec3 pos;
in vec3 normal;
in vec3 color;
uniform mat4 view;
uniform float mode;
uniform float show;
uniform float power;
uniform float scale;
out vec3 vN;
out vec3 vC;
out vec3 vP;
void main(){
 vec3 p=pos;
 gl_Position=view*vec4(p,1);
 vP=p;vC=color;vN=normal;
 if(mode==2.)gl_PointSize=clamp(scale/gl_Position.w,1.35,11.);
}
""",
    fragment_shader="""
#version 330
in vec3 vN;
in vec3 vC;
in vec3 vP;
out vec4 F;
uniform vec3 eye;
uniform float mode;
uniform float show;
uniform float power;
float slab(vec2 p,vec2 b,float r){
 vec2 d=abs(p)-b;
 return 1.-smoothstep(-r,r,length(max(d,0.))+min(max(d.x,d.y),0.));
}
void main(){
 vec3 c=vC; float a=show;
 if(mode==2.){
   float d=length(gl_PointCoord*2.-1.);
   if(d>1.) discard;
   a*=1.-smoothstep(.52,1.,d);
 }else if(mode==1.){
   vec2 p=vP.xy;
   float fade=1.-smoothstep(1.55,3.45,length(p*vec2(1.,.85)));
   float shadow=.16*slab(p-vec2(.16,.16),vec2(.77,1.32),.55)+.091*slab(p,vec2(.59,1.06),.34);
   for(int i=0;i<2;i++){
     vec2 pp=p-vec2(0.,1.*sign(float(i)-.5));
     shadow+=.12*slab(pp,vec2(.54,.12),.24);
     shadow+=.55*exp(-length((abs(pp)-vec2(.594,0.))*vec2(9.,13.)));
   }
   vec2 uv=p*4.;
   vec2 gr=abs(fract(uv-.5)-.5)/fwidth(uv);
   float line=1.-min(min(gr.x,gr.y),1.);
   c=vec3(1.)-(vec3(.045,.026,.012)+line*vec3(.105,.072,.049)+vec3(1.,.91,.84)*shadow)*fade;
 }else if(mode==4.){
   vec3 n=normalize(vN),v=normalize(eye-vP);
   if(dot(n,v)<0.)n=-n;
   vec3 r=reflect(-v,n);
   float fall=1.-smoothstep(-.72,-.10,vP.z);
   float under=smoothstep(-.15,.28,n.z);
   float u=atan(r.y,r.x);
   float b=.5+.5*sin(3.*u+r.z*1.75+.4);
   float studio=.17+.33*smoothstep(-.34,.51,r.z)+.16*b;
   float stripe=3.65*u+.49*r.z+.74*vP.x;
   studio+=.54*pow(abs(cos(stripe)),12.)*smoothstep(-.42,.05,r.z);
   studio+=.87*exp(-pow(abs(r.z-.21-.24*r.x)*11.,2.));
   studio+=.59*exp(-pow(abs(vP.z+.49+.054*cos(vP.x*4.))*15.,2.));
   studio+=.53*exp(-pow(abs(vP.z+.26)*9.,2.))*pow(max(0.,cos(vP.x*24.)),4.);
   studio-=.46*exp(-pow(abs(vP.z+.386)*19.,2.))*smoothstep(.52,.43,abs(vP.x));
   studio-=.35*exp(-pow(abs(vP.z+.59)*12.,2.));
   float base=.2+.26*under+.06*fall;
   float g=(base+.70*studio)*(.59+.41*fall);
   vec3 tGold=mix(vec3(.445,.212,.053),vec3(1.,.765,.367),smoothstep(.2,1.02,g));
   c=mix(tGold*(g*.76+.31),vec3(1.,.974,.83),smoothstep(1.,1.43,g));
   c*=.79+.21*smoothstep(.00,.4,n.z+.24);
   c+=.23*pow(1.-abs(dot(n,v)),4.);
   if(n.z>.15)c+=.29*exp(-pow(abs(vP.z+.436)*23.,2.))*pow(max(0.,cos(vP.x*24.)),2.);
   c+=.015*fract(sin(dot(floor(vP.xy*1800.),vec2(77.92,21.19)))*1791.);
 }else if(mode==0.){
   vec3 n=normalize(vN);vec3 v=normalize(eye-vP);
   if(dot(n,v)<0.)n=-n;
   vec3 l=normalize(vec3(-.6,-.7,1.45));
   float k=max(dot(n,l),0.);
   float r=pow(1.-max(dot(n,v),0.),3.);
   float spec=pow(max(0.,dot(normalize(l+v),n)),42.);
   c=c*(.63+.45*k+.08*n.z)+.06*r*vec3(.68,.83,1.)+.115*spec;
   if(vP.z<-.05)c*=.82+.18*smoothstep(-.76,-.10,vP.z);
   if(abs(vP.z)<.002){
     c*=1.-.17*exp(-abs(vP.y-.035)*18.);
     c+=vec3(.08,.071,.092)*exp(-pow(abs(vP.y-.46)*.98,2.)-pow(abs(vP.x+.5)*1.6,2.));
     c+=.09*pow(1.-max(dot(n,v),0.),3.)+.016*cos(vP.y*2.5+1.);
     c*=1.-.11*exp(-abs(vP.y-.06)*49.);
   }
   if(vC.r>.95 && vC.g>.69 && vC.b<.67)c=vC;
 }
 F=vec4(clamp(c*power,0.,1.),a);
}
""",
)


def unit(v):
    return np.asarray(v) / np.linalg.norm(v)


def mat(proj):
    prog["view"].write(proj.M.astype("f4").T.tobytes())
    prog["eye"].value = tuple(proj.eye)


class Cam:
    def __init__(self, az, el, d, target, focal=2000, cx=960, cy=540):
        self.R = f.look(az, el)
        self.target = A(target)
        self.eye = self.target + d * self.R[2]
        self.focal = focal
        self.center = A([cx, cy])
        self.dist = d
        E = np.eye(4)
        E[:3, :3] = self.R
        E[:3, 3] = -self.R @ self.eye
        h = 0.04
        q = 60
        K = A(
            [
                [2 * focal / W, 0, 1 - 2 * cx / W, 0],
                [0, -2 * focal / H, 2 * cy / H - 1, 0],
                [0, 0, -(q + h) / (q - h), -2 * q * h / (q - h)],
                [0, 0, -1, 0],
            ]
        )
        self.M = K @ E

    def __call__(self, p):
        v = (np.asarray(p) - self.eye) @ self.R.T
        return self.center - self.focal * v[..., :2] / v[..., 2:]


class Geo:
    def __init__(self, p, n, c):
        p = np.asarray(p).reshape(-1, 3)
        a = np.hstack(
            [p, np.broadcast_to(n, p.shape), np.broadcast_to(c, p.shape)]
        ).astype("f4")
        self.vbo = ctx.buffer(a.tobytes())
        self.vao = ctx.vertex_array(
            prog, [(self.vbo, "3f 3f 3f", "pos", "normal", "color")]
        )

    def render(self, mode=0, alpha=1, power=1, size=4):
        if alpha < 0.002:
            return
        prog["mode"].value = float(mode)
        prog["show"].value = float(alpha)
        prog["power"].value = float(power)
        prog["scale"].value = float(size)
        self.vao.render(gl.POINTS if mode == 2 else gl.TRIANGLES)

    def release(self):
        self.vbo.release()
        self.vao.release()


def begin(cam):
    ms.use()
    ms.clear(1, 1, 1, 1)
    mat(cam)


def finish():
    ctx.copy_framebuffer(out, ms)
    return Image.frombytes(
        "RGB", (W, H), out.read(components=3, alignment=1), "raw", "RGB", 0, -1
    )


floor = Geo(
    [
        [-8, -8, -0.761],
        [-8, 8, -0.761],
        [8, 8, -0.761],
        [-8, -8, -0.761],
        [8, -8, -0.761],
        [8, 8, -0.761],
    ],
    Z,
    [1, 1, 1],
)


@lru_cache(None)
def court():
    import table3d

    meshes = table3d.meshes()
    return [(v["group"], Geo(v["pos"], v["normal"], v["color"])) for v in meshes]


def draw_table(alpha=1, level=1):
    floor.render(1, alpha)
    for name, obj in court():
        obj.render(
            4 if name == "gold" else 0, alpha if name == "top" else level * alpha
        )


def tube(points, rgb, radius=0.006, lit=False):
    p = np.asarray(points)
    if len(p) < 2:
        return
    axis = p[-1] - p[0]
    aux = Y if abs(unit(axis)[1]) < 0.9 else Z
    a = np.linspace(0, math.tau, 12)
    tang = np.gradient(p, axis=0)
    u = np.cross(tang, aux)
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(tang, u)
    v /= np.linalg.norm(v, axis=1)[:, None]
    n = (
        u[:, None, :] * np.cos(a)[None, :, None]
        + v[:, None, :] * np.sin(a)[None, :, None]
    )
    zz = p[:, None, :] + n * radius

    def triangles(z):
        return np.stack(
            [z[:-1, :-1], z[1:, :-1], z[1:, 1:], z[:-1, :-1], z[1:, 1:], z[:-1, 1:]],
            axis=2,
        ).reshape(-1, 3)

    g = Geo(triangles(zz), triangles(n), A(rgb) / 255)
    g.render(0 if lit else 3)
    g.release()


@lru_cache(None)
def sphere_normals():
    t, b = np.mgrid[0 : math.tau : 39j, -np.pi / 2 : np.pi / 2 : 24j]
    z = np.stack([np.cos(t) * np.cos(b), np.sin(t) * np.cos(b), np.sin(b)], axis=-1)
    return np.stack(
        [z[:-1, :-1], z[1:, :-1], z[1:, 1:], z[:-1, :-1], z[1:, 1:], z[:-1, 1:]], axis=2
    ).reshape(-1, 3)


def ball(p, r, c):
    n = sphere_normals()
    g = Geo(r * n + p, n, A(c) / 255)
    g.render()
    g.release()


def cloud_data():
    k = f.key("b")
    xyz, colors, uv = f.cloud()
    return xyz, colors, uv


@lru_cache(None)
def cloud():
    xyz, colors, uv = cloud_data()
    return Geo(xyz, Z, colors / 255.0)


def cloud_in(cam, old, transform, alpha):
    z, co, uv = cloud_data()
    proj = cam(z)
    anchor = f.grid_map(uv, [0, 0, 255, 255], old)
    pt = f.mix(anchor, proj, transform)
    v = (z - cam.eye) @ cam.R.T
    v[:, :2] = (pt - cam.center) * (-v[:, 2:]) / cam.focal
    loc = v @ cam.R + cam.eye
    obj = Geo(loc, Z, co / 255.0)
    obj.render(2, alpha, 1, 38)
    obj.release()


def move(data):
    d = A(data)
    g = PchipInterpolator(d[:, 0], d[:, 1:], axis=0)
    return lambda t: g(np.clip(t, d[0, 0], d[-1, 0]))


def camera(data):
    v = move(data)

    def fn(t):
        p = v(t)
        return Cam(*p[:3], p[3:6], *p[6:])

    return fn
