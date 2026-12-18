"""Fixed-shape RGB lift for 320x180. Same 16 planes as camera_lift."""
import numpy as np
import torch
from torch.nn.functional import grid_sample
from .fusion import OFFSET, SHAPE


def chroma(color,rgb,weights,center,x,y,gamma):
    r,g,b = color.unbind()
    variance = ((rgb-color[...,None]).square().mean(0)*weights).sum(-1)/weights.sum(-1).clamp_min(.001)
    h = center[2].clamp_min(0)
    cosine = h/((x[:,None]-center[0]).square()+(y[None,:]-center[1]).square()+h*h).clamp_min(.001).sqrt()
    context = .5*(cosine+(h/50).clamp_max(1))
    features = torch.stack((r-g,b-.5*(r+g),variance.sqrt(),context))
    return gamma[:,None,None]*features*(weights.sum(-1)>0)


class LiftGraph:
    @torch.inference_mode()
    def __init__(self, ranges, session=None,chromatic=False,gamma=None,residual=None,*,priority=False):
        self.fast_stream = torch.cuda.Stream(priority=-1) if priority else None
        self.residual = residual
        if residual is not None:
            if not session or session.mirror:
                raise ValueError('GRU needs single-pass CUDA')
            self.hidden = torch.zeros((1,8,50,50),device='cuda',dtype=torch.float16)
            self.flow_host = torch.empty((200,200,2),pin_memory=True)
            self.hook = session.network.head[1].register_forward_hook(self.observe)
        self.chromatic = chromatic
        if chromatic:
            self.center = torch.zeros(3,device='cuda')
            self.gamma = gamma if gamma is not None else torch.zeros(4,device='cuda')
        self.session = session
        self.ready = torch.cuda.Event()
        self.host = torch.empty(SHAPE,dtype=torch.uint8,pin_memory=True)
        self.image = torch.zeros((180,320,3),dtype=torch.uint8,device='cuda')
        self.projection = torch.zeros((3,4),device='cuda')
        self.index = torch.zeros(4096,dtype=torch.long,device='cuda')
        self.power = torch.zeros(4096,device='cuda')
        self.radar = torch.zeros((3,200,200),device='cuda')
        self.has_radar = torch.zeros(1,device='cuda')
        self.x = torch.zeros((1,24,200,200),device='cuda')
        self.x[0,17] = torch.as_tensor(ranges,device='cuda')
        self.axes = [((torch.arange(n,device='cuda')+.5-float(o))*.5)
                     for n,o in zip(SHAPE,OFFSET)]
        self.scale = torch.tensor([2/319,2/179],device='cuda')
        self.luma = torch.tensor([.299,.587,.114],device='cuda')[:,None,None]
        self.buffers = [(buf,torch.zeros_like(buf,device='cpu',pin_memory=True))
                        for buf in (self.image,self.projection,self.index,self.power,self.radar,self.has_radar)]
        if chromatic:
            self.buffers.append((self.center,torch.zeros(3,pin_memory=True)))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.encode()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.encode()
        if residual is not None:
            self.hook.remove()
            self.hidden.zero_()

    def observe(self,module,inputs,features):
        residual,state = self.residual(features,self.hidden)
        self.hidden.copy_(state)
        self.flow_host.copy_(residual[0].permute(1,2,0).contiguous().float(),non_blocking=True)

    def encode(self):
        for device,host in self.buffers:
            device.copy_(host,non_blocking=True)
        voxels = torch.zeros(SHAPE,device='cuda')
        voxels.flatten().scatter_reduce_(0,self.index,self.power,reduce='amax')
        x = self.x[0]
        x[4:16] = (voxels[...,:12]>0).permute(2,0,1)
        x[16] = voxels.amax(-1)
        x[18:21] = self.radar
        x[23] = self.has_radar
        a,b,c = self.axes
        p = self.projection
        uv = (p[:,0,None,None,None]*a[None,:,None,None]+
              p[:,1,None,None,None]*b[None,None,:,None]+
              p[:,2,None,None,None]*c[None,None,None,:]+p[:,3,None,None,None])
        grid = (uv[:2]/uv[2].clamp_min(.01)).movedim(0,-1)*self.scale-1
        valid = (uv[2]>.01)&(grid.abs()<=1).all(-1)
        rgb = grid_sample(self.image.permute(2,0,1)[None].float()/255,
                          grid.reshape(1,200,-1,2),align_corners=True).reshape(3,*SHAPE)
        weights = valid*(voxels+.05)
        color = (rgb*weights).sum(-1)/weights.sum(-1).clamp_min(.001)
        x[21] = (color*self.luma).sum(0)
        x[22] = valid.any(-1)
        if self.chromatic:
            x[:4] = chroma(color,rgb,weights,self.center,a,b,self.gamma)
        if self.session:
            inputs = self.x.half().contiguous(memory_format=torch.channels_last)
            if self.session.mirror:
                labels = self.session.classify(inputs)
            else:
                from tools.urban_lab.fused_labels import single_max
                model = self.session.network
                labels = single_max(model(inputs,fuse_updates=model.compact_bias is not None and model.refiner is not None))
            self.host.copy_(labels[0],non_blocking=True)

    def run(self,lidar,camera,raster,has_radar,*,wait=True):
        q = np.floor(lidar[:,:3].astype('f')*2+OFFSET).astype(int)
        ok = ((q>=0)&(q<SHAPE)).all(1)
        image_buf,projection,idx,power,radar,flag = (buf.numpy() for _,buf in self.buffers[:6])
        if self.chromatic:
            self.buffers[-1][1].numpy()[:] = camera[2][:3,3] if camera else 0
        idx.fill(0)
        power.fill(0)
        idx[:ok.sum()] = np.ravel_multi_index(q[ok].T,SHAPE)
        power[:ok.sum()] = lidar[ok,3].clip(.001,1)
        radar[:] = raster[18:21]
        flag.fill(float(has_radar))
        if camera is None:
            projection.fill(0)
        else:
            image,K,T = camera
            image_buf[:] = image
            projection[:] = K@np.linalg.inv(T)[:3]
        if self.fast_stream is None:
            self.graph.replay()
            self.ready.record()
        else:
            # Respect resets on the default stream. Only the graph and host
            # transfers run at high priority. Callers wait on ready as usual.
            self.fast_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.fast_stream):
                self.graph.replay()
                self.ready.record()
        if wait:
            self.ready.synchronize()
        return self.x
