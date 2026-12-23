
// The former downstream exception hard-coded the Nanbeige QKV shape.
// Exercise both ranks of the generalized text loader without model/device I/O.
TEST(radiance213_rotated_nanbeige_qv_packing) {
    const std::string p = "model.layers.0.self_attn.";
    Adapter ad;
    ad.mods = {{p+"q_proj", 8, 6144, 3072, "BF16", "BF16", 31},
               {p+"v_proj", 8, 1024, 3072, "BF16", "BF16", 51}};
    write_adapter(&ad, "rad213_qv", base_cfg(8, 16, {"q_proj", "v_proj"}));
    const lora::TargetSet targets{"q_proj", "v_proj"};
    for (int world : {1,2}) {
        std::vector<lora::AdapterInfo> infos(world);
        for (int rank = 0; rank < world; ++rank) {
            const auto meta = llama_meta();
            const auto ctx = ctx_for(rank, world);
            Builder b(empty_registry(), meta, ctx);
            b.set_sources([](const std::string&, const Program&, WeightSource* out) {
                out->enc = rad_enc_plain(RAD_I8);
                rad_enc_copy_str(out->enc.transform, "fwht128");
                out->rank = 2; out->shape[0] = 8192; out->shape[1] = 3072;
                return (int)RAD_OK;
            });
            const char* name = "blk.0.attn_qkv.weight";
            REQUIRE_EQ(AR::map_concat(&b, name, {"model.layers.0.self_attn.q_proj.weight",
                "model.layers.0.self_attn.k_proj.weight", "model.layers.0.self_attn.v_proj.weight"}), RAD_OK);
            RadWeightDecl d{};
            d.dtype = RAD_I8; d.rank = 2; d.shape[0] = 8192/world; d.shape[1] = 3072;
            d.access = RAD_ACCESS_PER_TOKEN; d.shard = RAD_SHARD_ROW; d.group = AR::grp_layer(0);
            d.n_row_parts = 3;
            d.row_parts[0] = 6144/world;
            d.row_parts[1] = d.row_parts[2] = 1024/world;
            const auto w = rad_decl_weight(&b, name, &d);
            REQUIRE(w);
            auto op = gemm_op("gemm_nt_q", d.shape[0], 3072, "i8a8h", 1, 64,
                              {w,w}, {2,3}, true);
            op.base.set_i("group", 256);
            push_op(b, op);
            std::vector<lora::Site> sites;
            std::string err;
            REQUIRE_EQ(lora::build_sites(b.program(), targets, 8, &sites, &err), RAD_OK);
            REQUIRE_EQ(sites.size(), (size_t)1);
            REQUIRE(sites[0].fwht128_input);
            std::vector<lora::PackedSite> pools;
            int status = lora::load_adapter(ad.dir, sites, 8, &infos[rank], &pools, &err);
            if (status != RAD_OK) fprintf(stderr, "%s\n", err.c_str());
            REQUIRE_EQ(status, RAD_OK);
            REQUIRE_EQ(infos[rank].modules.size(), (size_t)2);
            for (const auto& mod : infos[rank].modules) {
                CHECK_EQ(mod.rank, 8);
                CHECK_EQ(mod.scale, 2.0f);
                CHECK_EQ(mod.pool, 0);
            }
            REQUIRE_EQ(pools.size(), (size_t)1);
            const auto& slot = pools[0];
            REQUIRE(!slot.empty);
            REQUIRE_EQ(slot.b.size(), (size_t)(d.shape[0]*16));
            for (int part : {0,1,2}) {
                auto begin = slot.b.begin() + 16 * (part == 0 ? 0 : part == 1 ? 6144 : 7168)/world;
                auto end = begin + 16 * d.row_parts[part];
                CHECK_EQ(std::any_of(begin, end, [](uint16_t x){return x != 0;}), part != 1);
            }
        }
        std::string err;
        CHECK_EQ(lora::check_placed(infos, &err), RAD_OK);
    }
}
