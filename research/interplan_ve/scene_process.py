"""Keep CUDA scene inference in a single, independent Python interpreter."""
import atexit
import os
import pickle
import socket
import subprocess
import sys
import traceback
from multiprocessing.connection import Connection


class SceneProcess:
    def __init__(self):
        host, child = socket.socketpair()
        self.link = Connection(host.detach())
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
        try:
            self.process = subprocess.Popen([sys.executable,__file__,str(child.fileno())],
                                            pass_fds=(child.fileno(),),env=env)
        finally:
            child.close()
        self.receive()
        atexit.register(self.close)

    def receive(self):
        okay, data = pickle.loads(self.link.recv_bytes())
        if not okay:
            raise RuntimeError(data)
        return data

    def extract(self,ctx):
        self.link.send_bytes(pickle.dumps(ctx,protocol=5))
        return self.receive()

    def close(self):
        self.link.close()
        self.process.wait()


def run(fd):
    link=Connection(fd)
    try:
        from ndp_mode_adapter.frozen_features import FrozenFeatures
        import torch
        torch.backends.cuda.matmul.allow_tf32=bool(os.environ.get("VE_SCENE_TF32"))
        backbone=FrozenFeatures(os.environ['NDPNET_CHECKPOINT'],'cuda')
        if os.environ.get("VE_FUSED_ATTENTION"):
            from fused_attention import install
            install(backbone.model)
        link.send_bytes(pickle.dumps((True,None)))
        with torch.inference_mode():
            while True:
                ctx=pickle.loads(link.recv_bytes())
                try:
                    features=backbone.extract(ctx,max_targets=len(ctx['metadata']['ordered_track_ids']),target_types=(1,2,3))
                except ValueError as exc:
                    if str(exc)!='No history-selected targets': raise
                    features=None
                link.send_bytes(pickle.dumps((True,features),protocol=5))
    except (EOFError,BrokenPipeError):
        pass
    except BaseException:
        link.send_bytes(pickle.dumps((False,traceback.format_exc())))
    finally:
        link.close()


if __name__=='__main__':
    run(int(sys.argv[1]))
