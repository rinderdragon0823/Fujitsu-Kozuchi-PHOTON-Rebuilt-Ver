"""PHOTON v1 single-file container."""
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile


MAGIC=b"PHOTON1\n"
ALIGNMENT=4096
HEADER_LIMIT=128*1024
PARTS=("base.gguf","hierarchy.gguf")
_HEX=frozenset("0123456789abcdef")


def aligned(offset):
    return (offset+ALIGNMENT-1)//ALIGNMENT*ALIGNMENT


def copy_verified(source,destination,length,expected):
    digest=hashlib.sha256()
    while length:
        data=source.read(min(length,8*1024*1024))
        if not data:
            raise ValueError("truncated PHOTON payload")
        length-=len(data)
        digest.update(data)
        destination.write(data)
    if digest.hexdigest()!=expected:
        raise ValueError("PHOTON payload fingerprint mismatch")


def pack(manifest,destination):
    from converter import PORTABLE
    if manifest.get("format")!=PORTABLE or destination.suffix.lower()!=".photon":
        raise ValueError("pack expects a portable HierGen manifest and a .photon destination")
    hierarchy=dict(manifest["hierarchy"])
    files=[Path(manifest["source"]["path"]),Path(hierarchy["weights"])]
    fingerprints=[hierarchy["source_sha256"],hierarchy["weights_sha256"]]
    hierarchy["weights"]=PARTS[1]
    manifest={**manifest,"source":{**manifest["source"],"path":PARTS[0]},"hierarchy":hierarchy}
    entries=[]
    offset=0
    for name,path,checksum in zip(PARTS,files,fingerprints,strict=True):
        size=path.stat().st_size
        entries.append({"name":name,"offset":offset,"size":size,"sha256":checksum})
        offset=aligned(offset+size)
    header=json.dumps({"format":"photon-container","version":1,"entries":entries,"runtime":manifest},
        separators=(",",":"),ensure_ascii=False).encode("utf-8")
    if len(header)>HEADER_LIMIT:
        raise ValueError("PHOTON header exceeds limit")
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        temporary=Path(folder)/"output.photon"
        with temporary.open("wb") as output:
            output.write(MAGIC+struct.pack("<Q",len(header))+header)
            origin=aligned(output.tell())
            for entry,path in zip(entries,files,strict=True):
                output.seek(origin+entry["offset"])
                with path.open("rb") as source:
                    copy_verified(source,output,entry["size"],entry["sha256"])
                    if source.read(1):
                        raise ValueError(f"file grew while packing: {path}")
            output.flush()
            os.fsync(output.fileno())
        if os.name=="nt":
            os.rename(temporary,destination)
        else:
            os.link(temporary,destination)
    return destination.resolve()


def inspect(stream):
    from converter import PORTABLE
    prefix=stream.read(16)
    if len(prefix)!=16 or prefix[:8]!=MAGIC:
        raise ValueError("invalid PHOTON v1 file header")
    (length,)=struct.unpack("<Q",prefix[8:])
    if not 1<=length<=HEADER_LIMIT:
        raise ValueError("invalid PHOTON header length")
    raw=stream.read(length)
    if len(raw)!=length:
        raise ValueError("truncated PHOTON header")
    header=json.loads(raw)
    if (not isinstance(header,dict) or header.get("format")!="photon-container"
            or type(header.get("version")) is not int or header["version"]!=1):
        raise ValueError("unsupported PHOTON container version")
    entries=header["entries"]
    if tuple(x["name"] for x in entries)!=PARTS:
        raise ValueError("invalid PHOTON payload list")
    runtime=header["runtime"]
    if runtime["format"]!=PORTABLE:
        raise ValueError("unsupported PHOTON runtime configuration")
    hierarchy,source=runtime["hierarchy"],runtime["source"]
    if (source["path"],hierarchy["weights"])!=PARTS:
        raise ValueError("invalid PHOTON managed paths")
    checksums=(hierarchy["source_sha256"],hierarchy["weights_sha256"])
    offset=0
    for entry,checksum in zip(entries,checksums,strict=True):
        if (type(entry["size"]) is not int or entry["size"]<=0
                or type(entry["offset"]) is not int or entry["offset"]!=offset):
            raise ValueError("invalid PHOTON payload extent")
        if (entry["sha256"]!=checksum or not isinstance(checksum,str)
                or len(checksum)!=64 or any(c not in _HEX for c in checksum)):
            raise ValueError("invalid PHOTON payload fingerprint")
        offset=aligned(offset+entry["size"])
    start=aligned(16+length)
    stream.seek(0,os.SEEK_END)
    if stream.tell()!=start+entries[-1]["offset"]+entries[-1]["size"] or entries[0]["size"]!=source["bytes"]:
        raise ValueError("unexpected PHOTON file size")
    return header,start,hashlib.sha256(raw).hexdigest()


def snapshot_path(folder):
    return folder/".verified.json"


def snapshot_entries(header,folder):
    return {entry["name"]:{"size":entry["size"],
            "mtime_ns":(folder/entry["name"]).stat().st_mtime_ns,"sha256":entry["sha256"]}
            for entry in header["entries"]}


def header_cache_path(cache,size,mtime_ns):
    return cache/(".header-%d-%d.json"%(size,mtime_ns))


def cached_header(bundle,cache):
    # Repeat launches skip even opening gigabytes of bundle: the parsed header
    # is tiny (<=128KB) and fully determines the resolve result. The cache file
    # is keyed by bundle size+mtime and revalidates the absolute path, so any
    # size or mtime change falls back to a full inspect; only mtime-preserving
    # tampering would be missed (same residual risk class as the verified
    # payload snapshot below).
    try:
        st=bundle.stat()
    except OSError:
        return None
    if not isinstance(st.st_size,int) or not isinstance(st.st_mtime_ns,int):
        return None
    try:
        recorded=json.loads(header_cache_path(cache,st.st_size,st.st_mtime_ns).read_text(encoding="utf-8"))
    except (OSError,ValueError):
        return None
    if not isinstance(recorded,dict) or recorded.get("path")!=str(bundle) \
            or recorded.get("size")!=st.st_size or recorded.get("mtime_ns")!=st.st_mtime_ns:
        return None
    header,start,key=recorded.get("header"),recorded.get("start"),recorded.get("key")
    if not isinstance(header,dict) or not isinstance(start,int) or not isinstance(key,str):
        return None
    return header,start,key


def store_header(bundle,cache,header,start,key):
    try:
        st=bundle.stat()
        record={"path":str(bundle),"size":st.st_size,"mtime_ns":st.st_mtime_ns,
                "start":start,"key":key,"header":header}
        target=header_cache_path(cache,st.st_size,st.st_mtime_ns)
        target.write_text(json.dumps(record,sort_keys=True),encoding="utf-8")
        for stale in cache.glob(".header-*.json"):
            if stale!=target:
                try:
                    stale.unlink()
                except OSError:
                    pass
    except OSError:
        pass


def resolve(bundle,cache):
    from converter import digest
    if bundle.suffix.lower()!=".photon":
        raise ValueError("runtime input must be a .photon file")
    bundle=Path(os.path.abspath(bundle))
    hit=cached_header(bundle,cache)
    if hit is not None:
        header,start,key=hit
    else:
        with bundle.open("rb") as stream:
            header,start,key=inspect(stream)
    cache.mkdir(parents=True,exist_ok=True)
    folder=cache/key
    def verify():
        for entry in header["entries"]:
            path=folder/entry["name"]
            if path.stat().st_size!=entry["size"] or digest(path)!=entry["sha256"]:
                raise ValueError(f"cached PHOTON payload fingerprint mismatch: {path.name}")
        snapshot_path(folder).write_text(json.dumps(snapshot_entries(header,folder),sort_keys=True),
                                         encoding="utf-8")
    def trusted():
        # A repeat launch skips re-hashing gigabytes when size, mtime and
        # the previously verified fingerprint all still match. Any size or
        # mtime change falls back to a full digest, so corruption is still
        # detected; only mtime-preserving tampering would be missed.
        try:
            recorded=json.loads(snapshot_path(folder).read_text(encoding="utf-8"))
        except (OSError,ValueError):
            return False
        for entry in header["entries"]:
            rec=recorded.get(entry["name"])
            if not isinstance(rec,dict) or rec.get("sha256")!=entry["sha256"]:
                return False
            try:
                st=(folder/entry["name"]).stat()
            except OSError:
                return False
            if st.st_size!=entry["size"] or st.st_size!=rec.get("size") \
                    or st.st_mtime_ns!=rec.get("mtime_ns"):
                return False
        return True
    if not folder.exists():
        with bundle.open("rb") as stream:
            with tempfile.TemporaryDirectory(dir=cache) as temporary:
                new=Path(temporary)/"bundle"
                new.mkdir()
                for entry in header["entries"]:
                    stream.seek(start+entry["offset"])
                    with (new/entry["name"]).open("xb") as output:
                        copy_verified(stream,output,entry["size"],entry["sha256"])
                snapshot_path(new).write_text(json.dumps(snapshot_entries(header,new),sort_keys=True),
                                              encoding="utf-8")
                try:
                    new.rename(folder)
                except OSError:
                    if not folder.is_dir():
                        raise
    if not trusted():
        verify()
    if hit is None:
        store_header(bundle,cache,header,start,key)
    return runtime_config(header,folder)


def runtime_config(header,folder):
    runtime=header["runtime"]
    runtime["source"]["path"]=str((folder/PARTS[0]).resolve())
    runtime["hierarchy"]["weights"]=str((folder/PARTS[1]).resolve())
    return runtime
