"""Single-GPU Qwen3 adapters, shared serializer and completion-only loss."""
def load_model(name,adapter=None,training=True,quant=True,rank=16):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
    from peft import LoraConfig,PeftModel,get_peft_model,prepare_model_for_kbit_training
    if not torch.cuda.is_available():raise RuntimeError('GPU training/inference requires CUDA')
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok=AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    kwargs=dict(device_map={'':0},torch_dtype=dtype,attn_implementation='sdpa')
    if quant:
        kwargs['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
    model=AutoModelForCausalLM.from_pretrained(name,**kwargs)
    if training:
        if quant:model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=False)
        model.config.use_cache=False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    if adapter:
        model=PeftModel.from_pretrained(model,adapter,is_trainable=training)
    elif training:
        cfg=LoraConfig(r=rank,lora_alpha=2*rank,lora_dropout=0.,target_modules='all-linear',task_type='CAUSAL_LM')
        model=get_peft_model(model,cfg)
    if training:model.train()
    else:model.eval()
    return model,tok

def render(tok,msgs,thinking=False):
    return tok.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True,enable_thinking=thinking)

def supervised(tok,rec,stage,limit):
    if stage=='cpt':
        ids=tok.encode(rec['text'],add_special_tokens=False)+[tok.eos_token_id]
        for i in range(0,len(ids),limit):
            if len(ids[i:i+limit])>1:yield (ids[i:i+limit],1)
        return
    # Keep the exact same prompt prefix as inference and mask every observation including tool outputs.
    for i,m in enumerate(rec['messages']):
        if m['role']!='assistant':continue
        prefix=render(tok,rec['messages'][:i])
        target=tok.encode(m['content'],add_special_tokens=False)+[tok.eos_token_id]
        if len(prefix)+len(target)<=limit:
            yield (prefix+target,len(prefix))
        elif rec.get('task')=='agent_review':
            raise ValueError(f"{rec['id']} turn {i} requires --length >= {len(prefix)+len(target)}")

def logps(model,example,temp=1.0):
    import torch
    from torch.nn import functional as F
    ids,cut=example
    tensor=torch.tensor([ids],device=model.device,dtype=torch.long)
    keep=len(ids)-cut+1
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=tensor.is_cuda and torch.cuda.is_bf16_supported()):
        logits=model(input_ids=tensor,use_cache=False,logits_to_keep=keep).logits[0,:-1]
    if logits.shape[0]!=keep-1:raise RuntimeError('unexpected logits shape')
    return -F.cross_entropy(logits.float()/temp,tensor[0,cut:],reduction='none')

def decode(model,tok,msgs,cap,thinking=False,temp=.8,max_context=8192):
    import torch
    prefix=render(tok,msgs,thinking)
    if len(prefix)+cap>max_context:raise ValueError(f'prompt too long: {len(prefix)} + {cap} > {max_context}')
    t=torch.tensor([prefix],device=model.device)
    sampling=(dict(do_sample=True,temperature=temp,top_k=0,top_p=1.) if temp>0
              else dict(do_sample=False,temperature=None,top_k=None,top_p=None))
    model.eval()
    with torch.no_grad():
        result=model.generate(input_ids=t,attention_mask=torch.ones_like(t),max_new_tokens=cap,
            use_cache=True,**sampling,repetition_penalty=1.,
            pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
    all_ids=result[0].tolist()
    suffix=all_ids[len(prefix):]
    text=tok.decode(suffix,skip_special_tokens=True).rsplit('</think>',1)[-1].strip()
    return text,(all_ids,len(prefix)),bool(suffix and suffix[-1]==tok.eos_token_id)
