// Recording builder only. No payload bytes, device allocation or kernel launch.
TEST(efficient_214_shared_packed_head_and_full_runs) {
    for (int world : {1, 2}) for (int rank = 0; rank < world; ++rank) {
        RadBuilder b;
#ifdef EFFICIENT_RAD_DIRECTORY
        MetaKV mk(RadModelMeta{});
        mk.m.n_layers = 52;
        mk.m.head_dim = 128;
        mk.m.rms_eps = 1e-5f;
        mk.m.rope_theta = 500000;
        auto add = [&](const char* name, const unsigned char* bytes, std::vector<int64_t> shape) {
            RadEncoding enc{};
            std::memcpy(&enc, bytes, sizeof(enc));
            b.encs.emplace_back(name, enc);
            b.shapes[name] = std::move(shape);
        };
#include <directory.inc>
#else
        auto mk = muse_dflash2_meta();
#endif
        mk.m.n_embd = 6656;
        mk.m.n_ff = 19968;
        mk.m.n_vocab = 202048;
        mk.m.n_head = 32;
        mk.m.n_head_kv = 2;
#ifndef EFFICIENT_RAD_DIRECTORY
        mk.set("draft.hidden_size", "6656").set("draft.vocab_size", "202048")
          .set("draft.dflash_config.block_size", "16");
        b.encs = muse_dflash2_iqr_encs(true);
        // Mirror Efficient’s 512-row gate/up runs in the synthetic fixture.
        b.encs.insert(b.encs.begin(), {"ffn_gate_up.", muse_iqr_v4_enc(RAD_U4, 512)});
        for (auto key : {"token_embd.", "output."})
            b.encs.emplace_back(key, rad_enc_plain(RAD_U4));
#endif
        auto ctx = spec_ctx(rank, world, 15);
        REQUIRE_EQ(museglimmer::declare(&b, mk.meta(), &ctx), RAD_OK);
        const auto& m = museglimmer::g_model[rad_build_slot(&ctx)];
        REQUIRE(m.have_df2);
        CHECK_EQ(m.df2.w_thead, m.w_lm_head);
        CHECK(!m.df2.w_lm);
#ifdef EFFICIENT_RAD_DIRECTORY
        CHECK_EQ(m.df2.cfg.scap, 0.0);
        CHECK_EQ(m.df2.cfg.block, 16);
#else
        CHECK_EQ(m.df2.cfg.scap, 20.0);
        CHECK(m.df2.op_dcap);
#endif
        auto* log = find_b(b, "df_dlog");
        REQUIRE(log);
        CHECK_EQ(log->d.dtype, (uint32_t)RAD_F32);
        CHECK_EQ(log->d.shape[1], 202048 / world);
        auto* tok = find_w(b, "token_embd.weight");
        REQUIRE(tok);
        CHECK_EQ(tok->d.dtype, (uint32_t)RAD_U4);
        for (int l = 0; l < mk.m.n_layers; ++l) {
            const auto prefix = "blk." + std::to_string(l);
            auto* gu = find_w(b, (prefix+".ffn_gate_up.weight").c_str());
            auto* dn = find_w(b, (prefix+".ffn_down.weight").c_str());
            REQUIRE(gu && dn);
            if (world == 1) {
                CHECK_EQ(gu->d.shape[0], 39936);
                CHECK_EQ(dn->d.shape[1], 19968);
                continue;
            }
            REQUIRE(gu->span_set && dn->span_set);
            const int64_t lo = rank ? 10240 : 0, hi = rank ? 19968 : 10240;
            CHECK_EQ(gu->span_lo, lo);
            CHECK_EQ(gu->span_hi, hi);
            CHECK_EQ(dn->span_lo, lo);
            CHECK_EQ(dn->span_hi, hi);
            CHECK_EQ(dn->d.shape[1], hi - lo);
            REQUIRE_EQ(gu->d.n_row_parts, 2);
            for (int j : {0,1}) CHECK_EQ(gu->d.row_parts[j], hi - lo);
        }
    }
}

TEST(efficient_214_rejects_unrelated_drafter) {
    auto mk = muse_dflash2_meta();
    RadBuilder b;
    b.encs = muse_dflash2_iqr_encs(false);
    auto ctx = spec_ctx(0, 1, 3);
    CHECK_EQ(museglimmer::declare(&b, mk.meta(), &ctx), RAD_E_UNSUPPORTED);
}
