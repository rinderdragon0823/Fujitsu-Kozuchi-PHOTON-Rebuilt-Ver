"""Convert GGUF models and run .photon bundles with Shino Engine."""
import argparse
import codecs
from datetime import datetime
import json
import os
from pathlib import Path
from uuid import uuid4
import re
import subprocess
import sys
from gguf import GGUFReader

from bundle import resolve
from converter import DEFAULT_WORKER
from gpu import add_arguments, arguments as gpu_arguments, require_gpu

_END_GEN=re.compile(r"\{%-?\s*(?:end)?generation\s*-?%\}")


def chat_template(source):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    reader=GGUFReader(source)
    field=reader.get_field("tokenizer.chat_template")
    if field is None:
        return None
    pattern=field.contents()
    if not isinstance(pattern,str):
        raise ValueError("the GGUF's default chat template must be a string")
    def raise_exception(message):
        raise ValueError(message)
    environment=ImmutableSandboxedEnvironment()
    environment.globals.update(raise_exception=raise_exception,
                               strftime_now=lambda fmt:datetime.now().strftime(fmt))
    template=environment.from_string(_END_GEN.sub("",pattern))
    extra={}
    vocabulary=reader.get_field("tokenizer.ggml.tokens")
    for token in ("bos","eos"):
        field=reader.get_field(f"tokenizer.ggml.{token}_token_id")
        if field is not None and f"{token}_token" in pattern and vocabulary is not None:
            extra[f"{token}_token"]=vocabulary.contents(int(field.contents()))
    architecture=reader.get_field("general.architecture").contents()
    if architecture=="inkling2_loop":
        extra["reasoning_effort"]="none"
    def render(history):
        text=template.render(messages=history,tools=[],documents=[],
                add_generation_prompt=True,enable_thinking=False,**extra)
        if architecture=="inkling2_loop" and text.endswith("<|end_message|>"):
            text+="<|message_model|><|content_text|>"
        return text
    render.preserve_inkling = architecture == "inkling2_loop"
    return render


def render_request(render, history):
    from jinja2 import TemplateError
    if render is None:
        return {"messages": history}
    text = render(history)
    request = {"prompt": text}
    if getattr(render, "preserve_inkling", False):
        return request
    last = next((i for i in range(len(history)-1, -1, -1)
                 if history[i]["role"] == "user"), None)
    if last is None:
        return request
    nonce = uuid4().hex
    start, end = f"PHOTON{nonce}START", f"PHOTON{nonce}END"
    body = history[last]["content"]
    if not body.strip():
        return request
    left = len(body)-len(body.lstrip())
    right = len(body.rstrip())
    probe_history = list(history)
    probe_history[last] = {**history[last], "content":
        body[:left] + start + body[left:right] + end + body[right:]}
    try:
        probe = render(probe_history)
    except (TemplateError, ValueError, TypeError):
        return request
    if probe.count(start) != 1 or probe.count(end) != 1:
        return request
    before, marked = probe.split(start)
    if end not in marked:
        return request
    middle, after = marked.split(end, 1)
    if not middle or before + middle + after != text:
        return request
    return {"prompt": text,
            "rendered_user_bytes": [len(before.encode("utf-8")),
                                      len((before + middle).encode("utf-8"))]}


class WorkerSession:
    """One persistent serve-internal worker serving many sequential requests.

    Spawning a worker costs a process launch plus CUDA init plus a full model
    load (about 0.9s here); the worker already loops over stdin requests with
    the model loaded once, and it handles each request independently, so
    reusing one process removes the per-request startup latency. Every reply
    is token-identical to a fresh-spawn run for the same config and request.
    """

    def __init__(self, worker, config, context, device, threads, gpu_options=()):
        command=[str(worker.resolve()),"serve-internal",str(context),str(threads),device,*gpu_options]
        self.proc=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                   encoding="utf-8",bufsize=1)
        try:
            self.proc.stdin.write(json.dumps(config,ensure_ascii=False)+"\n")
            self.proc.stdin.flush()
            first=self.proc.stdout.readline()
            if not first or not json.loads(first).get("ready"):
                raise RuntimeError("Shino Engine worker failed during startup")
        except Exception:
            self.close()
            raise

    def request(self, request):
        proc=self.proc
        if proc.poll() is not None:
            raise RuntimeError("Shino Engine worker exited unexpectedly")
        proc.stdin.write(json.dumps(request,ensure_ascii=False)+"\n")
        proc.stdin.flush()
        line=proc.stdout.readline()
        if not line:
            raise RuntimeError("Shino Engine worker exited during generation")
        return json.loads(line)

    def close(self):
        proc=self.proc
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def chat(worker,config,context,device,threads,max_tokens,prompt,render,gpu_options):
    command=[str(worker.resolve()),"serve-internal",str(context),str(threads),device,*gpu_options]
    with subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           encoding="utf-8",bufsize=1) as proc:
        try:
            proc.stdin.write(json.dumps(config,ensure_ascii=False)+"\n")
            proc.stdin.flush()
            first=proc.stdout.readline()
            if not first or not json.loads(first).get("ready"):
                raise RuntimeError("Shino Engine worker failed during startup")
            history=[]
            decode=codecs.getincrementaldecoder("utf-8")("replace").decode
            read_json=json.loads
            write=proc.stdin.write
            flush=proc.stdin.flush
            while True:
                if prompt is None:
                    try:
                        text=input("You> ").strip()
                    except EOFError:
                        break
                    if text in ("/exit","/quit"):break
                    if text=="/clear":
                        history.clear()
                        continue
                    if not text:continue
                else:
                    text=prompt
                history.append({"role":"user","content":text})
                document=render_request(render, history)
                request={**document,"budget":max_tokens,"stream":True,
                         "temperature":0,"top_p":1,"seed":42}
                write(json.dumps(request,ensure_ascii=False)+"\n")
                flush()
                print("Shino Engine> ",end="",flush=True)
                for line in proc.stdout:
                    result=read_json(line)
                    if "piece" in result:
                        print(decode(bytes(result["piece"])),end="",flush=True)
                        write("continue\n")
                        flush()
                    elif "error" in result:
                        raise RuntimeError(result["error"])
                    elif "tokens" in result:
                        print(decode(b"",final=True))
                        history.append({"role":"assistant","content":result["text"]})
                        break
                else:
                    raise RuntimeError("Shino Engine worker exited during generation")
                if prompt is not None:break
        finally:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill();proc.wait()


def chat_command(argv):
    parser=argparse.ArgumentParser(prog=f"{Path(sys.argv[0]).name} chat",
                                   description="Start a Shino Engine session with a .photon model.")
    parser.add_argument("bundle",type=Path)
    parser.add_argument("--worker",type=Path,default=DEFAULT_WORKER)
    parser.add_argument("--device",choices=("cpu","cuda","gpu"),default="cpu")
    add_arguments(parser)
    parser.add_argument("--threads",type=int,default=min(os.cpu_count() or 4,8),
                        help="CPU threads (default: available cores, capped at 8)")
    parser.add_argument("--max-tokens",type=int,default=256)
    parser.add_argument("--context",type=int,default=65536)
    parser.add_argument("--prompt")
    parser.add_argument("--bundle-cache",type=Path,default=Path(".photon/bundles"))
    args=parser.parse_args(argv)
    require_gpu(parser,args)
    config=resolve(args.bundle,args.bundle_cache)
    render=chat_template(Path(config["source"]["path"]))
    chat(args.worker,config,args.context,args.device,args.threads,args.max_tokens,args.prompt,render,
         gpu_arguments(args))
    return 0


def serve_command(argv):
    parser=argparse.ArgumentParser(description="Serve JSON Lines requests with one persistent worker")
    parser.add_argument("bundle",type=Path)
    parser.add_argument("--worker",type=Path,default=DEFAULT_WORKER)
    parser.add_argument("--device",choices=("cpu","cuda","gpu"),default="cpu")
    add_arguments(parser)
    parser.add_argument("--threads",type=int,default=min(os.cpu_count() or 4,8),
                        help="CPU threads (default: available cores, capped at 8)")
    parser.add_argument("--context",type=int,default=65536)
    parser.add_argument("--bundle-cache",type=Path,default=Path(".photon/bundles"))
    args=parser.parse_args(argv)
    require_gpu(parser,args)
    config=resolve(args.bundle,args.bundle_cache)
    with WorkerSession(args.worker,config,args.context,args.device,args.threads,
                       gpu_arguments(args)) as session:
        for line in sys.stdin:
            line=line.strip()
            if not line:
                continue
            try:
                request=json.loads(line)
            except ValueError as error:
                print(json.dumps({"error":f"invalid request line: {error}"}),flush=True)
                continue
            print(json.dumps(session.request(request),ensure_ascii=False),flush=True)
    return 0


def devices_command(argv):
    parser=argparse.ArgumentParser(prog=f"{Path(sys.argv[0]).name} devices",
                                   description="List the inference devices visible to Shino Engine.")
    parser.add_argument("--worker",type=Path,default=DEFAULT_WORKER)
    args=parser.parse_args(argv)
    return subprocess.run([str(args.worker.resolve()),"devices"],check=False).returncode


def _errors():
    # Evaluated only when an exception is in flight, so the success path
    # never pays the jinja2 import. devices_command cannot raise the chat-only
    # members, making the wider tuple behavior-identical there.
    import jinja2
    return (OSError,ValueError,TypeError,KeyError,RuntimeError,EOFError,
            jinja2.TemplateError,KeyboardInterrupt)


def main():
    # devices_command only parses --worker and runs the worker, so the wider
    # chat error tuple cannot trigger there; one dispatch covers both.
    if sys.argv[1:2]==["devices"] or sys.argv[1:2]==["chat"] or sys.argv[1:2]==["serve"]:
        command={"devices":devices_command,"chat":chat_command,"serve":serve_command}[sys.argv[1]]
        try:
            return command(sys.argv[2:])
        except _errors() as error:
            print(f"shino-engine: {error}",file=sys.stderr)
            return 1
    parser=argparse.ArgumentParser(description=__doc__,
        epilog="Subcommands: 'chat MODEL [--device cpu|cuda|gpu]' to run a model, "
               "'serve MODEL' to serve JSON Lines requests with one persistent worker, "
               "'devices' to list inference devices")
    parser.add_argument("gguf",nargs="?",type=Path)
    parser.add_argument("--worker",type=Path,default=DEFAULT_WORKER)
    parser.add_argument("--output-dir",type=Path,default=Path(".photon"))
    parser.add_argument("--sidecar",type=Path)
    parser.add_argument("--calibration-device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--calibration-backend",choices=("auto","torch","native"),default="auto")
    parser.add_argument("-o","--output",type=Path,help="Path for the resulting .photon file")
    args=parser.parse_args()
    try:
        entry=args.gguf or Path(input("GGUF> ").strip())
        source=entry.expanduser().resolve()
        if not source.is_file():raise ValueError(f"GGUF file not found: {source}")
        if not args.worker.is_file():raise ValueError("build the worker with python3 build.py first")
        output=args.output or args.output_dir/(source.stem+".photon")
        if output.suffix.lower()!=".photon":
            raise ValueError("output path must end in .photon")
        output.parent.mkdir(parents=True,exist_ok=True)
        converter=Path(__file__).with_name("converter.py")
        command=[sys.executable,"-X","utf8",str(converter),"--worker",str(args.worker),
                 "convert",str(source),str(output),"--calibration-device",args.calibration_device,
                 "--calibration-backend",args.calibration_backend]
        if args.sidecar:
            command+=["--sidecar",str(args.sidecar)]
        else:
            command+=["--sidecar-dir",str(source.parent)]
            local_weights=Path.home()/"ShinoEngine/artifacts/inkling-nipek-photon/hiergen-completion-pilot"
            if local_weights.is_dir():
                command+=["--sidecar-dir",str(local_weights)]
        return subprocess.run(command,check=False).returncode
    except (OSError,ValueError,KeyError,RuntimeError,EOFError,KeyboardInterrupt) as error:
        print(f"shino-engine: {error}",file=sys.stderr)
        return 1


if __name__=="__main__":
    sys.exit(main())
