import argparse
from hashlib import sha256
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description="Instrument the pinned native engine-input boundary for one pair")
    p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path)
    args=p.parse_args()
    raw=args.source.read_bytes()
    if sha256(raw).hexdigest() != "48ecdd351a6b5816797c10723d44115e11b168447d38afd6d76db17da8b713c5":
        raise ValueError("engine source differs")
    text=raw.decode()
    anchor='''        """Dispatch request from client."""
        if request_type == EngineCoreRequestType.WAKEUP:'''
    new='''        from dense_qkvz_engine_admission import dispatch, Path
        return dispatch(self, request_type, request, Path("/radiance-observer"), EngineCoreRequestType.ADD)

    def _ie026_stock_client(self, request_type, request):
'''+anchor
    drain='''        # Inputs deferred during the last step precede anything still queued.'''
    new_drain='''        from dense_qkvz_engine_admission import release, Path
        release(self, Path("/radiance-observer"), EngineCoreRequestType.ADD)
'''+drain
    for a,b in [(anchor,new),(drain,new_drain)]:
        if text.count(a)!=1:
            raise ValueError("engine staging anchor drifted")
        text=text.replace(a,b)
    compile(text,str(args.destination),"exec")
    with args.destination.open("x") as out:
        out.write(text)


if __name__ == "__main__":
    main()
