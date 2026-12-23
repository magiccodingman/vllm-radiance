// Recording builder only. No model bytes, device allocation or kernel launch.
TEST(efficient_213_shared_packed_head_and_full_runs) {
    for (int world : {1, 2}) for (int rank = 0; rank < world; ++rank) {
        auto mk = muse_dflash2_meta();
        mk.m.n_embd = 6656;
        mk.m.n_ff = 19968;
        mk.m.n_vocab = 202048;
        mk.m.n_head = 64;
        mk.m.n_head_kv = 8;
        mk.set("draft.hidden_size", "6656").set("draft.vocab_size", "202048")
          .set("draft.dflash_config.block_size", "16");
        RadBuilder b;
        b.encs = muse_dflash2_iqr_encs(true);
        for (auto key : {"token_embd.", "output."})
            b.encs.emplace_back(key, rad_enc_plain(RAD_U4));
        auto ctx = spec_ctx(rank, world, 15);
        REQUIRE_EQ(museglimmer::declare(&b, mk.meta(), &ctx), RAD_OK);
        const auto& m = museglimmer::g_model[rad_build_slot(&ctx)];
        REQUIRE(m.have_df2);
        CHECK_EQ(m.df2.w_thead, m.w_lm_head);
        CHECK(!m.df2.w_lm);
        CHECK_EQ(m.df2.cfg.scap, 20.0);
        CHECK(m.df2.op_dcap);
        auto* log = find_b(b, "df_dlog");
        REQUIRE(log);
        CHECK_EQ(log->d.dtype, (uint32_t)RAD_F32);
        CHECK_EQ(log->d.shape[1], 202048 / world);
        auto* tok = find_w(b, "token_embd.weight");
        REQUIRE(tok);
        CHECK_EQ(tok->d.dtype, (uint32_t)RAD_U4);
        if (world == 2) {
            auto* gu = find_w(b, "blk.0.ffn_gate_up.weight");
            auto* dn = find_w(b, "blk.0.ffn_down.weight");
            REQUIRE(gu && dn);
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

TEST(efficient_213_rejects_unrelated_drafter) {
    auto mk = muse_dflash2_meta();
    RadBuilder b;
    b.encs = muse_dflash2_iqr_encs(false);
    auto ctx = spec_ctx(0, 1, 3);
    CHECK_EQ(museglimmer::declare(&b, mk.meta(), &ctx), RAD_E_UNSUPPORTED);
}
