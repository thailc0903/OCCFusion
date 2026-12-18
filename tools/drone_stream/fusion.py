"""Gravity-aligned occupancy evidence and calibrated camera projection."""
import numpy as np
import cv2

SHAPE = (200,200,16)
OFFSET = np.array([100.,100.,3.],np.float32)


def compile_carve():
    import ctypes
    import subprocess
    from pathlib import Path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as scratch:
        lib = Path(scratch)/'rays.so'
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-fopenmp-simd','-ffp-contract=off','-shared','-fPIC',
                        Path(__file__).with_name('rays.cpp'),'-o',lib],check=True)
        module = ctypes.CDLL(str(lib))
        kernel = module.rays
    ptr = np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    kernel.argtypes = [ctypes.c_int,ptr,ptr,ptr]
    kernel.restype = None
    cloud = np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags='C_CONTIGUOUS')
    module.health_scatter.argtypes = [ctypes.c_int,cloud,ctypes.c_int,ptr]
    module.health_scores.argtypes = [ptr]*5
    module.health_scatter.restype = module.health_scores.restype = None

    def point_health(lidar,radar):
        def scatter(points,width):
            points = np.ascontiguousarray(points,dtype=np.float64)
            if points.ndim!=2 or points.shape[1]!=width or len(points)>2**31-1:
                raise ValueError('Unexpected point dimensions')
            out = np.zeros((200,200,width-2),'f')
            module.health_scatter(len(points),points,width,out)
            return out
        def total(grid,k):
            return cv2.boxFilter(grid,-1,(k,k),normalize=False,borderType=cv2.BORDER_CONSTANT)
        laser,doppler = np.empty((2,200,200),'f')
        density = total(scatter(lidar,4),9)
        motion = scatter(radar,6)
        module.health_scores(density,total(motion,7),total(motion,11),laser,doppler)
        return laser,doppler

    grid = np.ctypeslib.ndpointer(dtype='f',shape=SHAPE,flags='C_CONTIGUOUS')
    module.integrate.argtypes = [grid,grid,grid,
        np.ctypeslib.ndpointer(dtype='f',shape=SHAPE[:2],flags='C_CONTIGUOUS'),
        ctypes.c_float,ctypes.c_int,np.ctypeslib.ndpointer(dtype=bool,shape=SHAPE,flags='C_CONTIGUOUS')]
    module.integrate.restype = ctypes.c_double
    plane = np.ctypeslib.ndpointer(dtype=np.uint8,shape=SHAPE[:2],flags='C_CONTIGUOUS')
    module.pack_plane.argtypes = [plane,np.ctypeslib.ndpointer(dtype=np.uint8,shape=(80000,),flags='C_CONTIGUOUS')]
    module.pack_plane.restype = ctypes.c_int
    def pack(src):
        out = np.empty(80000,np.uint8)
        n = module.pack_plane(np.ascontiguousarray(src.T[::-1]),out)
        return out[:n].tobytes()
    module.geometry_map.argtypes = [grid,plane]
    module.prior_map.argtypes = [grid,grid,ctypes.c_float,plane]
    module.prior_map.restype = None
    def prior_map(memory,teacher,scale):
        out = np.empty(SHAPE[:2],np.uint8)
        module.prior_map(memory,teacher,scale,out)
        return out
    module.label_map.argtypes = [np.ctypeslib.ndpointer(dtype=np.uint8,shape=SHAPE,flags='C_CONTIGUOUS'),plane]
    module.geometry_map.restype = module.label_map.restype = None
    module.guard_map.argtypes = [*module.label_map.argtypes,plane]
    module.guard_map.restype = None

    def guard_map(labels):
        out = np.empty(SHAPE[:2],np.uint8)
        obstacles = np.empty_like(out)
        module.guard_map(np.ascontiguousarray(labels),out,obstacles)
        return out,obstacles.view(bool)

    def project(src):
        out = np.empty(SHAPE[:2],np.uint8)
        fn = module.geometry_map if src.dtype==np.float32 else module.label_map
        fn(np.ascontiguousarray(src),out)
        return out

    def integrate(memory,car,air,quality,decay,fresh):
        if not memory.flags.writeable:
            raise ValueError('Read-only map')
        if any(np.shares_memory(memory,src) for src in (car,air,quality)):
            raise ValueError('Map and input buffers must be independent')
        gain = np.empty(SHAPE,bool)
        pct = module.integrate(memory,car,air,quality,decay,int(fresh),gain)
        return gain,pct

    def native(points,origin,*,out=None):
        end = np.ascontiguousarray(points[:,:3],dtype='f')*2+OFFSET
        if end.shape!=(len(points),3):
            raise ValueError('Expected XYZ points')
        start = np.ascontiguousarray(np.broadcast_to(np.asarray(origin,'f')*2+OFFSET,end.shape))
        if out is None:
            out = np.zeros(SHAPE,'f')
        else:
            if out.shape!=SHAPE or out.dtype!=np.float32 or not out.flags.c_contiguous:
                raise ValueError('Expected contiguous float32 ray buffer')
            out.fill(0)
        kernel(len(end),end,start,out)
        return out
    native.integrate = integrate
    native.project = project
    native.guard_map = guard_map
    native.pack = pack
    native.prior_map = prior_map
    native.point_health = point_health
    return native


def carve(points,origin):
    """Sample clipped rays at half-voxel steps, bounding temporary memory."""
    out = np.zeros(SHAPE,np.float32)
    if not len(points):
        return out
    end = points[:,:3].astype('f')*2+OFFSET
    start = np.broadcast_to(np.asarray(origin,'f')*2+OFFSET,end.shape)
    def indices(v):
        return tuple(np.floor(v[((v>=0)&(v<SHAPE)).all(-1)]).astype(np.int32).T)
    for i in range(0,len(end),512):
        b = end[i:i+512]
        a = start[i:i+512]
        delta = a-b
        span = np.maximum(1,np.abs(delta).max(1))
        # March backwards from return. Clip using slab intersections.
        inv = 1/np.where(abs(delta)<1e-8,1e-8,delta)
        t0,t1 = -b*inv,(np.asarray(SHAPE,dtype='f')-b)*inv
        lo = np.maximum(np.minimum(t0,t1).max(1),0)
        hi = np.minimum(np.maximum(t0,t1).min(1),1)
        count = int(np.ceil(np.maximum(0,(hi-lo)*span).max()*2))
        if count:
            t = lo[:,None]+(np.arange(count,dtype='f')+.5)/(span[:,None]*2)
            r,c = np.nonzero(t<hi[:,None])
            out[indices(b[r]+delta[r]*t[r,c,None])] = -.45
    out[indices(end)] = 1.25
    return out


def air_ground(car,air,health=1.,temperature=1.):
    if temperature<=0 or not np.isfinite(temperature):
        raise ValueError('Temperature must be positive')
    weight = np.clip(np.asarray(health),0,1)
    if weight.ndim==2:
        weight = weight[...,None]
    prior = air*weight/temperature
    blind = car==0
    gain = blind & (prior!=0)
    return np.clip(car+prior,-6,6),gain,100*float(gain.sum())/max(1,int(blind.sum()))


def camera_lift(image,K,world_from_camera,device):
    import torch
    from torch.nn.functional import grid_sample
    h,w = image.shape[:2]
    inv = np.linalg.inv(world_from_camera)
    projection = torch.as_tensor(K@inv[:3],device=device,dtype=torch.float32)
    x,y,z = [((torch.arange(n,device=device,dtype=torch.float32)+.5-float(o))*.5)
             for n,o in zip(SHAPE,OFFSET)]
    uv = (projection[:,0,None,None,None]*x[None,:,None,None]+
          projection[:,1,None,None,None]*y[None,None,:,None]+
          projection[:,2,None,None,None]*z[None,None,None,:]+projection[:,3,None,None,None])
    depth = uv[2]
    grid = (uv[:2]/depth.clamp_min(.01)).movedim(0,-1)
    grid = grid*grid.new_tensor([2/(w-1),2/(h-1)])-1
    valid = (depth>.01)&(grid.abs()<=1).all(-1)
    src = torch.as_tensor(image.copy(),device=device).permute(2,0,1)[None].float()/255
    rgb = grid_sample(src,grid.reshape(1,200,-1,2),align_corners=True).reshape(3,*SHAPE)
    return rgb*valid,valid


def scatter_vfe(points,device):
    """Max reflectance and occupancy by voxel, including empty clouds."""
    import torch
    p = torch.as_tensor(points,dtype=torch.float32,device=device)
    q = (2*p[:,:3]+p.new_tensor(OFFSET)).floor().long()
    mask = ((q>=0)&(q<q.new_tensor(SHAPE))).all(1)
    x,y,z = q[mask].T
    output = p.new_zeros(SHAPE)
    output.flatten().scatter_reduce_(0,(x*200+y)*16+z,p[mask,3].clamp(.001,1),reduce='amax')
    return output


_axis = np.arange(200)*.5-49.75
_x,_y = np.meshgrid(_axis,_axis,indexing='ij')
_ground_grid = np.stack([_x,_y,np.zeros_like(_x),np.ones_like(_x)]).reshape(4,-1)
# A 15x15 binary neighborhood has only 226 possible probabilities.
_prob = (np.arange(256)/225).astype('f')
_entropy_term = _prob*np.log2(_prob.clip(1e-6))/3


def local_entropy(bins):
    entropy = np.zeros(bins.shape,np.float32)
    for k in range(8):
        count = cv2.boxFilter((bins==k).view('uint8'),cv2.CV_8U,(15,15),normalize=False)
        entropy -= cv2.LUT(count,_entropy_term)
    return entropy


def health(camera,lidar,radar,projection=None,*,point_health=None,rgb=False):
    """Signal-derived local quality. No weather labels or annotations."""
    cam = np.zeros(SHAPE[:2],'f')
    if camera:
        for image,P in zip(camera,projection,strict=True):
            pixels = cv2.cvtColor(image,cv2.COLOR_RGB2GRAY if rgb else cv2.COLOR_BGR2GRAY)
            gray = pixels.astype('f')
            grad = cv2.magnitude(cv2.Sobel(gray,-1,1,0),cv2.Sobel(gray,-1,0,1))
            bins = pixels >> 5 if pixels.dtype==np.uint8 else np.clip(gray//32,0,7)
            entropy = local_entropy(bins)
            quality = (cv2.blur(grad,(15,15))/80).clip(0,1)*(1-entropy.clip(0,1))
            u,v,d = np.asarray(P)[:3]@_ground_grid
            depth = d.clip(.01)
            def coords(a):
                return (a/depth).reshape(200,200).astype('f')
            score = cv2.remap(quality,coords(u),coords(v),cv2.INTER_LINEAR)
            cam = np.maximum(cam,score*(d.reshape(cam.shape)>0))
    if point_health and lidar.shape[1:]==(4,) and radar.shape[1:]==(6,) and lidar.dtype==radar.dtype==np.float64:
        return (cam,*point_health(lidar,radar))
    def scatter(points,values):
        g = np.zeros((*cam.shape,values.shape[-1]),'f')
        ij = np.floor(points[:,:2]*2+100).astype(int)
        mask = ((ij>=0)&(ij<200)).all(1)
        np.add.at(g,tuple(ij[mask].T),values[mask])
        return g
    def total(g,k):
        return cv2.boxFilter(g,-1,(k,k),normalize=False,borderType=cv2.BORDER_CONSTANT)
    dist = np.linalg.norm(lidar[:,:2],axis=1)
    support = (dist>=2)&(dist<10)&(lidar[:,2]>-.5)
    count,near = np.moveaxis(total(scatter(lidar,np.column_stack((np.ones(len(lidar)),support))),9),-1,0)
    laser = (count/(count+4))/(1+near/(count+1))
    scores = []
    speed = radar[:,3:5]
    motion = scatter(radar,np.column_stack((np.ones(len(radar)),speed,(speed**2).sum(1))))
    for k in (7,11):
        n,vx,vy,power = np.moveaxis(total(motion,k),-1,0)
        mean2 = vx**2+vy**2
        scores.append((mean2+.05*n*n)/(n*power+.05*n*n+1e-5))
    doppler = ((scores[0]+scores[1])*.5).clip(0,1)
    return cam,laser,doppler


def streak_fraction(images):
    """Estimate prevalence of persistent bright narrow streaks across cameras."""
    density = []
    for image in images:
        g = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype('f')
        if min(g.shape)<10:
            continue
        peaks = g[:,3:-3]-np.maximum(g[:,:-6],g[:,6:])>24
        # Reject isolated hot pixels and horizontal edges.
        linked = cv2.dilate(peaks.astype('uint8'),np.ones((1,5),'uint8'))
        density.append((peaks[4:-4]&linked[:-8]&linked[8:]).mean())
    return float(np.clip((np.median(density)-.003)/.009,0,1)) if density else 0.


def config_weights(cam,laser,doppler,streak=0.):
    # Prefer the measured LiDAR branch when persistent image streaks affect
    # camera-only depth cues. Retain a nonzero fallback in unobserved cells.
    return dict(CR=.02+cam*doppler*(1-.8*streak),
                CL=.04+laser*(.2+.8*cam)+streak*(.5+laser),
                CLR=.05+(laser+.4*doppler+.25*cam)*(1-.45*streak))
