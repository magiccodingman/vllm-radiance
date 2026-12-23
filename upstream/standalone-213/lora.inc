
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
            auto meta = llama_meta(); meta.n_layers = 22; meta.n_embd = 3072;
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

// Muse uses separate projected rows and a language_model prefix. Exercise
// the host packer for the rotated trellis family with synthetic weights and the Efficient first/last layer shapes.
TEST(radiance213_muse_rotated_text_lora) {
    auto prefix = [](int l) {
        return "model.language_model.layers." + std::to_string(l) + ".self_attn.";
    };
    const lora::TargetSet targets{"q_proj", "v_proj"};
    Adapter ad;
    for (int l : {0, 51}) {
        ad.mods.push_back({prefix(l)+"q_proj", 8, 4096, 6656, "BF16", "BF16", 5});
        ad.mods.push_back({prefix(l)+"v_proj", 8, 256, 6656, "BF16", "BF16", 6});
    }
    write_adapter(&ad, "rad213_muse", base_cfg(8, 16, {"q_proj","v_proj"}));
    for (int world : {1,2}) {
        std::vector<lora::AdapterInfo> infos(world);
        for (int rank = 0; rank < world; ++rank) {
            auto meta = llama_meta(); meta.n_layers = 52; meta.n_embd = 6656;
            const auto ctx = ctx_for(rank, world);
            Builder b(empty_registry(), meta, ctx);
            b.set_sources([](const std::string& name, const Program&, WeightSource* out) {
                const bool q = name.find(".attn_q.") != std::string::npos;
                RadEncoding e{};
                rad_enc_copy_str(e.scheme, "trellis");
                rad_enc_copy_str(e.transform, "fwht128");
                rad_enc_add_plane(&e, "codes", q ? RAD_U4 : RAD_U5, 1, 1);
                rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
                const int t = rad_enc_add_table(&e, "trellis", RAD_I8, 65536, 1);
                e.plane[t].block[0] = q ? 1024 : 128;
                e.plane[t].block[1] = 1;
                rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
                rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
                out->enc = e;
                out->rank = 2; out->shape[0] = q ? 4096 : 256; out->shape[1] = 6656;
                return (int)RAD_OK;
            });
            // Layer 52 is a negative control for the drafter boundary.
            for (int l : {0, 51, 52}) for (bool q : {true, false}) {
                const auto key = "blk." + std::to_string(l) + (q ? ".attn_q.weight" : ".attn_v.weight");
                const char* name = key.c_str();
                std::string src = prefix(l) + (q ? "q_proj.weight" : "v_proj.weight");
                REQUIRE_EQ(AR::map_copy(&b, name, src.c_str()), RAD_OK);
                RadWeightDecl d{};
                d.dtype = q ? RAD_U4 : RAD_U5;
                d.rank = 2; d.shape[0] = (q ? 4096 : 256)/world; d.shape[1] = 6656;
                d.access = RAD_ACCESS_PER_TOKEN; d.shard = RAD_SHARD_ROW; d.group = AR::grp_layer(l);
                const auto w = rad_decl_weight(&b, name, &d);
                REQUIRE(w);
                push_op(b, gemm_op("gemm_nt_q", d.shape[0], 6656, "i8a8h", 1, 64, {w}, {2}, true));
            }
            std::vector<lora::Site> sites;
            std::string err;
            REQUIRE_EQ(lora::build_sites(b.program(), targets, 8, &sites, &err), RAD_OK);
            REQUIRE_EQ(sites.size(), (size_t)4);
            for (const auto& site : sites) CHECK(site.fwht128_input);
            std::vector<lora::PackedSite> pools;
            int status = lora::load_adapter(ad.dir, sites, 8, &infos[rank], &pools, &err);
            if (status != RAD_OK) fprintf(stderr, "%s\n", err.c_str());
            REQUIRE_EQ(status, RAD_OK);
            REQUIRE_EQ(pools.size(), (size_t)4);
            for (const auto& pool : pools) CHECK(!pool.empty);
            if (const auto* dir = std::getenv("RAD213_SIGNED_CARDS")) {
                lora::AdapterInfo info;
                std::vector<lora::PackedSite> pos, neg;
                const std::string folder(dir);
                REQUIRE_EQ(lora::load_adapter(folder+"/plus", sites, 8, &info, &pos, &err), RAD_OK);
                REQUIRE_EQ(lora::load_adapter(folder+"/minus", sites, 8, &info, &neg, &err), RAD_OK);
                REQUIRE_EQ(pos.size(), (size_t)4);
                REQUIRE_EQ(neg.size(), pos.size());
                for (size_t i = 0; i < pos.size(); ++i) {
                    CHECK(pos[i].a == neg[i].a);
                    CHECK(pos[i].scale == neg[i].scale);
                    REQUIRE(!pos[i].empty && !neg[i].empty);
                    REQUIRE_EQ(pos[i].b.size(), neg[i].b.size());
                    CHECK(std::equal(pos[i].b.begin(), pos[i].b.end(), neg[i].b.begin(),
                          [](uint16_t x, uint16_t y) {return (x ^ y) == 0x8000;}));
                }
            }
            REQUIRE_EQ(infos[rank].modules.size(), (size_t)4);
            for (const auto& mod : infos[rank].modules) {
                CHECK_EQ(mod.rank, 8);
                CHECK_EQ(mod.scale, 2.0f);
            }
        }
        std::string err;
        CHECK_EQ(lora::check_placed(infos, &err), RAD_OK);
    }
}
