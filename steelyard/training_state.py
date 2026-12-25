"""Adam and sampling state for single-GPU, single-pass checkpoints."""
import hashlib
import random


def weight_id(folder):
    h=hashlib.sha256()
    with (folder/'adapter_model.safetensors').open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def snapshot(path,folder,model,opt,rng,step,attempts,calls):
    import numpy as np
    import torch
    state=np.random.get_state()
    data=dict(step=step,attempts=attempts,judge_calls=calls,weights=weight_id(folder),
              parameters=[k for k,p in model.named_parameters() if p.requires_grad],
              optimizer=opt.state_dict(),shuffle=rng.getstate(),python=random.getstate(),
              numpy=(state[0],state[1].tolist(),*state[2:]),
              cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
    temp=path.with_suffix('.part')
    torch.save(data,temp)
    temp.replace(path)


def restore(path,folder,model,opt,rng,step,attempts,calls):
    import numpy as np
    import torch
    data=torch.load(path,map_location='cpu',weights_only=True)
    if ((data['step'],data['attempts'],data['judge_calls'])!=(step,attempts,calls)
            or data['weights']!=weight_id(folder) or data['shuffle']!=rng.getstate()
            or data['parameters']!=[k for k,p in model.named_parameters() if p.requires_grad]
            or len(data['cuda'])!=torch.cuda.device_count()):
        raise ValueError('Training state does not match weights, data cursor or device count')
    opt.load_state_dict(data['optimizer'])
    rng.setstate(data['shuffle'])
    random.setstate(data['python'])
    ns=data['numpy']
    np.random.set_state((ns[0],np.asarray(ns[1],dtype='uint32'),*ns[2:]))
    torch.set_rng_state(data['cpu'])
    torch.cuda.set_rng_state_all(data['cuda'])
