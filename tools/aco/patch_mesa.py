"""Patch Mesa 26.3.2 so that its Vulkan driver for AMD, without a graphics card, writes a compute kernel's machine code for BuildAcoUNet.py.

usage: patch_mesa.py <mesa source>, then BuildMesa.sh's commands

A kernel finds what it is given by s3, the high half of the tables' addresses, s4, the descriptors' low half, and the registers after it: the other tables'
and the push constants'. Mesa has the high half as a constant, and may put push constants into registers.

From Valarck's builds of dlssg-to-xefg (experiments/aco-win-rdna2/patch_mesa.py and dump.inc, GPL-3.0). See NOTICE.md."""
import sys
from pathlib import Path

mesa = Path(sys.argv[1])
if (mesa / 'VERSION').read_text().strip() != '26.3.2':
    raise SystemExit('not Mesa 26.3.2')


def replace(name, old, new):
    path = mesa / name
    text = path.read_text()
    if text.count(old) != 1:
        raise SystemExit(f'{name}: found {text.count(old)} times: {old}')
    path.write_text(text.replace(old, new))


replace('src/amd/vulkan/nir/radv_nir_lower_descriptors.c', '   return nir_pack_64_2x32_split(b, ptr, nir_imm_int(b, state->address32_hi));\n',
        '   return nir_pack_64_2x32_split(b, ptr, get_scalar_arg(b, 1, state->args->descriptors[31]));\n')
replace('src/amd/vulkan/radv_shader_args.c', '   if (!info->inline_push_constant_mask)\n',
        '   if (info->stage == MESA_SHADER_COMPUTE || !info->inline_push_constant_mask)\n')
# RDNA 3 and later have no s0 and s1 for the scratch memory any more. The kernels' shells (BuildAcoUNet.py) count them, and RDNA 2 still has them
replace('src/amd/vulkan/radv_shader_args.c', '            uint32_t mask = info->desc_set_used_mask;\n', '''\
            if (info->stage == MESA_SHADER_COMPUTE) {
               for (unsigned i = gfx_level >= GFX11 ? 0 : 2; i < 3; i++)
                  ac_add_arg(&state->args->ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, NULL);
               ac_add_arg(&state->args->ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &state->args->descriptors[31]);
               state->args->num_user_sgprs += gfx_level >= GFX11 ? 4 : 2;
            }
            uint32_t mask = info->desc_set_used_mask;
''')

# What it asks a newer libdrm than Ubuntu 24.04's for is one number of a card, for what it does to every address where a program may have left memory out on
# purpose. The mod's buffers are whole, and their addresses are Windows' own, whose bits nobody may clear
replace('meson.build', "    'version': '2.4.133',\n", "    'version': '2.4.125',\n")
replace('src/amd/common/ac_gpu_info.c', '      r = ac_drm_query_sw_info(dev, amdgpu_sw_info_address_prt_wa_control_bit, &info->address_prt_wa_control_bit);\n',
        '      r = -1;\n')
replace('src/amd/common/ac_gpu_info.c', '   out->has_smem_with_null_prt_bug = info->gfx_level <= GFX12 && info->gfx_level != GFX9 && info->family != CHIP_GFX1156;\n',
        '   out->has_smem_with_null_prt_bug = false;\n')

# The chips of RDNA 2, 3, 3.5 and 4 that Mesa's own list for a run without a card doesn't have, each from the one in it that is the most like it. The compiler
# asks for the family, the version, and how many vector registers there are
replace('src/amd/drm-shim/amdgpu_noop_drm_shim.c', '   if (gpu_id) {\n', '''\
   static const struct {
      const char *name, *like;
      uint32_t external_rev, device_id, version, vgprs;
   } more[] = {
      {"navi22", "navi21", 0x32, 0x73DF, 0xa0302, 1024},
      {"navi23", "navi21", 0x3C, 0x73FF, 0xa0304, 1024},
      {"navi24", "navi21", 0x46, 0x743F, 0xa0305, 1024},
      {"navi32", "navi31", 0x20, 0x747E, 0xb0003, 1536},
      {"strix_halo", "strix1", 0xC0, 0x1586, 0xb0501, 1536},
      {"krackan1", "strix1", 0x40, 0x1114, 0xb0502, 1024},
      {"gfx1153", "strix1", 0x50, 0x1902, 0xb0503, 1024},
      {"gfx1200", "gfx1201", 0x40, 0x7590, 0xc0000, 1536},
   };
   for (uint32_t i = 0; gpu_id && i < ARRAY_SIZE(more); i++) {
      if (strcasecmp(more[i].name, gpu_id))
         continue;
      static struct amdgpu_device made;
      for (uint32_t k = 0; k < num_amdgpu_devices; k++) {
         if (!strcmp(amdgpu_devices[k].name, more[i].like))
            memcpy(&made, &amdgpu_devices[k], sizeof(made));
      }
      if (!made.name)
         break;
      made.name = more[i].name;
      made.dev.external_rev = more[i].external_rev;
      made.dev.device_id = more[i].device_id;
      made.dev.num_shader_visible_vgprs = more[i].vgprs;
      made.hw_ip_gfx.ip_discovery_version = made.hw_ip_compute.ip_discovery_version = more[i].version;
      amdgpu_dev = &made;
      return;
   }

   if (gpu_id) {
''')

# body.bin and config.json into the folder that the process runs in
dump = '''\
   if (info->stage == MESA_SHADER_COMPUTE && binary->type == RADV_BINARY_TYPE_LEGACY && getenv("XEMFG_ACO_EXPORT")) {
      struct radv_shader_binary_legacy *bin = (struct radv_shader_binary_legacy *)binary;
      const struct ac_shader_config *c = &binary->config;
      struct radv_shader_binary_layout x = radv_shader_binary_get_layout(bin);
      FILE *fp = fopen("body.bin", "wb");
      if (!fp || fwrite(x.code, 1, bin->code_size, fp) != bin->code_size || fclose(fp))
         abort();
      fp = fopen("config.json", "w");
      if (!fp)
         abort();
      fprintf(fp, "{\\"sgprs\\":%u,\\"vgprs\\":%u,\\"lds\\":%u,\\"scratch\\":%u,\\"spills\\":%u,\\"code_bytes\\":%u,\\"wave\\":%u,"
                  "\\"float_mode\\":%u,\\"wgp\\":%u,\\"ordered\\":%u,\\"user_sgprs\\":%u,\\"input_sgprs\\":%u}\\n",
              c->num_sgprs, c->num_vgprs, DIV_ROUND_UP(c->lds_size, 512), c->scratch_bytes_per_wave, c->spilled_vgprs + c->spilled_sgprs, bin->code_size,
              info->wave_size, c->float_mode, c->wgp_mode, c->mem_ordered, args->num_user_sgprs, args->ac.num_sgprs_used);
      fclose(fp);
   }
'''
replace('src/amd/vulkan/radv_shader.c', '''\
   if (!radv_postprocess_binary_config(compiler_info, binary, args)) {
      free(binary);
      return NULL;
   }

   return binary;
''', '''\
   if (!radv_postprocess_binary_config(compiler_info, binary, args)) {
      free(binary);
      return NULL;
   }

''' + dump + '''
   return binary;
''')
