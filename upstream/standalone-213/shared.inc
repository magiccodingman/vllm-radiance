            // Restricted to the Efficient packed INT4 artifact. Never load as a general plugin.
            if (!m.iqr_v4 || !m.w_lm_head || g.n_embd != 6656 || g.n_vocab_all != 202048 ||
                (g.world != 1 && g.world != 2) || g.act_dtype != RAD_BF16 ||
                weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16) != RAD_U4)
                return RAD_E_UNSUPPORTED;
            m.df2.w_thead = m.w_lm_head;
            o.on_wire = [](RadBuilder*, const Geom& dg, int64_t, int64_t,
                           Dflash2&, Dflash2::Wire&, void*) -> int {
                return Dflash2::head_sharded(dg) == (dg.world == 2) &&
                       Dflash2::head_rows(dg) * dg.world == dg.n_vocab_all
                       ? RAD_OK : RAD_E_UNSUPPORTED;
            };
