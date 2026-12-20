# IE-018 layer-5 attention localization

Stacked from !94 at `377444b9ffa23c93561e2ff730d33c8518d4cf81`.
The checkpoint config identifies zero-based layer 5 as GDN linear attention.
The experiment retained the original Timestamp forced history, position
12298, guarded HC substitution, and stock-default behavior.

The passive GDN probe reused the IE-017 observation entry points and
did not activate any legacy state replacement path. The exact model/head
observations, frozen stock controls and candidate repeats matched IE-017.
In candidate solo versus mixed, layer-5 input and the observed GDN stages
through gated norm matched on both ranks while the layer output differed.
This rules out propagation through the observed inputs and prior GDN state
for this replay. It does not qualify general execution at either geometry.

The source installer lives in `benchmarks/conformance/native/stock_order`.
Stage the frozen IE-017 focal inputs and reproduce its original matrix,
launch constraints, marker guards and source manifest with `install_layer5.py`.
For the projection probe, also pass the pinned image's stock `linear.py`
as the second argument, mount the instrumented copy in the same image and
include `layer5_projection.py` in the mounted observer directory.
Analyze with `assess_layer5.py RUN FROZEN_TIMESTAMP_JSON IE017_FOCAL_JSON`
or `assess_layer5_projection.py` with the same arguments. Any raw BF16
rows stay in the guarded scratch capture directory.

With the projection probe, matched BF16 inputs had 0/2048 differences on
both ranks. The rank-local GEMMs had one differing element each before
all-reduce (rank 0 index 1833, rank 1 index 824). The reduced output
differed at 1833, and the captured output was exactly the BF16-rounded sum
of the two observed rank-local outputs in both geometries. This localizes
the first surviving difference to the rank-local GDN output projection.
The observed linear method was unquantized. Device-kernel symbols and
accumulation order were not traced in this experiment.

`reference_layer5.py CHECKPOINT CAPTURES PROJECTION_JSON` computes the
independent FP64 reference for the disputed indices plus three controls
from the original checkpoint's rank-sliced BF16 matrix. It also verifies
the rounded collective result. The FP64 result is diagnostic; exact
stock-solo remains the acceptance oracle. This campaign made no change
to projection arithmetic.
