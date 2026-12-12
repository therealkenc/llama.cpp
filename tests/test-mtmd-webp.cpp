#include "mtmd-helper.h"
#include "mtmd.h"

#include <cstdio>
#include <fstream>
#include <ios>
#include <iterator>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 2) {
        return 1;
    }
    // The fixture is a file, so neither ffprobe nor ffmpeg can be found under it.
    auto opt = mtmd_helper_init_opt_default();
    opt.video_params.ffmpeg_bin_dir = argv[1];

    std::ifstream file(argv[1], std::ios::binary);
    const std::vector<unsigned char> data(std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{});
    mtmd_helper_media_meta meta = {};
    if (data.empty() || mtmd_helper_get_media_meta(data.data(), data.size(), opt, &meta) != 0 ||
        meta.type != MTMD_HELPER_MEDIA_TYPE_IMAGE || meta.width != 48 || meta.height != 48) {
        std::fprintf(stderr, "Expected native WebP metadata for a 48x48 image\n");
        return 1;
    }

    mtmd_helper_bitmap_wrapper result = mtmd_helper_bitmap_init_from_file(nullptr, argv[1], false, opt);
    const bool valid = result.bitmap && !result.video_ctx && mtmd_bitmap_get_nx(result.bitmap) == 48 &&
                       mtmd_bitmap_get_ny(result.bitmap) == 48 &&
                       mtmd_bitmap_get_n_bytes(result.bitmap) == 48 * 48 * 3 && mtmd_bitmap_get_data(result.bitmap);
    std::printf("native static WebP decode: %s\n", valid ? "passed" : "failed");
    mtmd_bitmap_free(result.bitmap);
    mtmd_helper_video_free(result.video_ctx);
    return valid ? 0 : 1;
}
