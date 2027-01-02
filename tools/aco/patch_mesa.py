"""Patch Mesa 25.2.8 so that its Vulkan driver for AMD, without a graphics card, writes a compute kernel's machine code for BuildAcoUNet.py.

usage: patch_mesa.py <mesa source>, then BuildMesa.sh's commands

A kernel finds what it is given by s3, the high half of the tables' addresses, s4, the descriptors' low half, and the registers after it: the other tables'
and the push constants'. Mesa has the high half as a constant, and may put push constants into registers.

From Valarck's builds of dlssg-to-xefg (experiments/aco-win-rdna2/patch_mesa.py and dump.inc, GPL-3.0). See NOTICE.md."""
import sys
from pathlib import Path

vulkan = Path(sys.argv[1]) / 'src/amd/vulkan'
if (Path(sys.argv[1]) / 'VERSION').read_text().strip() != '25.2.8':
    raise SystemExit('not Mesa 25.2.8')


def replace(name, old, new):
    path = vulkan / name
    text = path.read_text()
    if text.count(old) != 1:
        raise SystemExit(f'{name}: found {text.count(old)} times: {old}')
    path.write_text(text.replace(old, new))


replace('nir/radv_nir_apply_pipeline_layout.c', 'nir_imm_int(b, state->address32_hi));',
        'get_scalar_arg(b, 1, state->args->descriptor_sets[31]));')
replace('radv_shader_args.c', '   if (!info->inline_push_constant_mask)\n',
        '   if (info->stage == MESA_SHADER_COMPUTE || !info->inline_push_constant_mask)\n')
replace('radv_shader_args.c', '         uint32_t mask = info->desc_set_used_mask;\n', '''\
         if (info->stage == MESA_SHADER_COMPUTE) {
            ac_add_arg(&args->ac, AC_ARG_SGPR, 1, AC_ARG_INT, NULL);
            ac_add_arg(&args->ac, AC_ARG_SGPR, 1, AC_ARG_INT, &args->descriptor_sets[31]);
            args->num_user_sgprs += 2;
         }
         uint32_t mask = info->desc_set_used_mask;
''')

# The chips of RDNA 3, 3.5 and 4 that Mesa's own list for a run without a card doesn't have
replace('winsys/null/radv_null_winsys.c', '   [CHIP_GFX1201] = {0x7550, 16, true},\n', '''\
   [CHIP_GFX1201] = {0x7550, 16, true},
   [CHIP_NAVI32] = {0x747E, 16, true},
   [CHIP_NAVI33] = {0x7480, 8, true},
   [CHIP_PHOENIX] = {0x15BF, 4, false},
   [CHIP_GFX1200] = {0x7590, 8, true},
   [CHIP_GFX1150] = {0x150E, 4, false},
   [CHIP_GFX1151] = {0x1586, 8, false},
   [CHIP_GFX1152] = {0x1114, 2, false},
   [CHIP_GFX1153] = {0x1902, 2, false},
''')
# There it takes RDNA 3.5 for RDNA 3, whose code needs other waits. With a card, ac_gpu_info.c sets this
replace('winsys/null/radv_null_winsys.c', '         else if (gpu_info->family >= CHIP_NAVI31)\n', '''\
         else if (gpu_info->family >= CHIP_GFX1150)
            gpu_info->gfx_level = GFX11_5;
         else if (gpu_info->family >= CHIP_NAVI31)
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
              c->num_sgprs, c->num_vgprs, c->lds_size, c->scratch_bytes_per_wave, c->spilled_vgprs + c->spilled_sgprs, bin->code_size, info->wave_size,
              c->float_mode, (c->rsrc1 >> 29) & 1, (c->rsrc1 >> 30) & 1, args->num_user_sgprs, args->ac.num_sgprs_used);
      fclose(fp);
   }
'''
path = vulkan / 'radv_shader.c'
text = path.read_text()
at = text.index('   return binary;', text.index('if (!radv_postprocess_binary_config(device, binary, args)) {'))
path.write_text(text[:at] + dump + text[at:])
