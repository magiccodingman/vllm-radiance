    // IQR V4 recovers a code from predecessor rows within one circular run.
    // L.declare applies the same logical interval to each stacked gate/up part.
    int64_t ff_lo = 0, ff_hi = 0;
    if (m.iqr_v4) {
        if (g.world < 1 || g.world > 2 || g.n_ff <= 0 ||
            g.n_ff > INT64_MAX / g.world) return RAD_E_UNSUPPORTED;
        const int64_t width = g.n_ff * g.world;
        qad::Partition plan(width);
        if (!plan.require(m.rot_group)) return RAD_E_UNSUPPORTED;
        for (int l = 0; l < g.n_layer; ++l) {
            for (const char* proj : {"ffn_gate_up", "ffn_down"}) {
                RadEncoding e{};
                if (!weight_enc(b, nm.f("blk.%d.%s.weight", l, proj), &e))
                    return RAD_E_INVAL;
                if (e.n_planes != 5 || !linear_w8h_rowf(e) ||
                    linear_w8h_form(e) != W8hForm::Trellis) return RAD_E_UNSUPPORTED;
                const auto* t = rad_enc_plane(&e, "trellis");
                const auto* mad = rad_enc_plane(&e, "trellis.mad");
                const auto* codes = rad_enc_plane(&e, "codes");
                if (!t || !mad || !codes || t->kind != RAD_PLANE_TABLE ||
                    t->dtype != RAD_I8 || t->extent[0] != 65536 || t->extent[1] != 1 ||
                    t->block[0] <= 0 || t->block[1] != 1 ||
                    mad->kind != RAD_PLANE_TABLE || mad->dtype != RAD_U32 ||
                    mad->extent[0] != 2 || mad->extent[1] != 1 ||
                    codes->kind != RAD_PLANE_TILED || codes->block[0] != 1 ||
                    codes->block[1] != 1 || (codes->dtype != RAD_U4 &&
                    codes->dtype != RAD_U5 && codes->dtype != RAD_U3))
                    return RAD_E_UNSUPPORTED;
                if (!strcmp(proj, "ffn_gate_up")) {
                    if (!plan.require(t->block[0])) return RAD_E_UNSUPPORTED;
                } else if (!plan.require(linear_w8h_group(e))) {
                    return RAD_E_UNSUPPORTED;
                }
            }
        }
        qad::Span span{};
        if (!plan.span(g.world, g.rank, span)) return RAD_E_UNSUPPORTED;
        if (span.size() != g.n_ff) {
            ff_lo = span.first;
            ff_hi = span.end;
            g.n_ff = span.size();
            fprintf(stderr, "IQR full-run FFN rank %d [%lld,%lld)\n",
                    g.rank, (long long)ff_lo, (long long)ff_hi);
        }
    }
