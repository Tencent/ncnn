// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include <stdio.h>
#include <string.h>
#include <string>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

typedef BY_HANDLE_FILE_INFORMATION FileInfo;

static bool get_file_info(const char* path, FileInfo& info)
{
    HANDLE file = CreateFileA(path, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING, 0, NULL);
    if (file == INVALID_HANDLE_VALUE)
        return false;

    BOOL ret = GetFileInformationByHandle(file, &info);
    CloseHandle(file);
    return ret != 0;
}

static bool same_file(const FileInfo& a, const FileInfo& b)
{
    return a.dwVolumeSerialNumber == b.dwVolumeSerialNumber && a.nFileIndexHigh == b.nFileIndexHigh && a.nFileIndexLow == b.nFileIndexLow;
}
#else
#include <sys/stat.h>

typedef struct stat FileInfo;

static bool get_file_info(const char* path, FileInfo& info)
{
    return stat(path, &info) == 0;
}

static bool same_file(const FileInfo& a, const FileInfo& b)
{
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino;
}
#endif

static int copy_param(const char* parampath, FILE* outparamfp, int* total_layer_count, int* total_blob_count)
{
    // resolve model namespace from XYZ.param
    const char* lastslash = strrchr(parampath, '/');
    const char* name = lastslash == NULL ? parampath : lastslash + 1;
    const char* dot = strrchr(name, '.');
    std::string ns = dot ? std::string(name).substr(0, dot - name) : std::string(name);

    FILE* fp = fopen(parampath, "rb");

    if (!fp)
    {
        fprintf(stderr, "fopen %s failed\n", parampath);
        return -1;
    }

    int nscan = 0;
    int magic = 0;
    nscan = fscanf(fp, "%d", &magic);
    if (nscan != 1 || magic != 7767517)
    {
        fprintf(stderr, "read magic failed %d\n", nscan);
        fclose(fp);
        return -1;
    }

    int layer_count = 0;
    int blob_count = 0;
    nscan = fscanf(fp, "%d %d", &layer_count, &blob_count);
    if (nscan != 2)
    {
        fprintf(stderr, "read layer_count and blob_count failed %d\n", nscan);
        fclose(fp);
        return -1;
    }

    *total_layer_count += layer_count;
    *total_blob_count += blob_count;

    for (int i = 0; i < layer_count; i++)
    {
        char layer_type[33];
        char layer_name[257];
        int bottom_count = 0;
        int top_count = 0;
        nscan = fscanf(fp, "%32s %256s %d %d", layer_type, layer_name, &bottom_count, &top_count);
        if (nscan != 4)
        {
            fprintf(stderr, "read layer params failed %d\n", nscan);
            fclose(fp);
            return -1;
        }

        fprintf(outparamfp, "%-24s %s/%-24s %d %d", layer_type, ns.c_str(), layer_name, bottom_count, top_count);

        for (int j = 0; j < bottom_count; j++)
        {
            char bottom_name[257];
            nscan = fscanf(fp, "%256s", bottom_name);
            if (nscan != 1)
            {
                fprintf(stderr, "read bottom_name failed %d\n", nscan);
                fclose(fp);
                return -1;
            }

            fprintf(outparamfp, " %s/%s", ns.c_str(), bottom_name);
        }

        for (int j = 0; j < top_count; j++)
        {
            char top_name[257];
            nscan = fscanf(fp, "%256s", top_name);
            if (nscan != 1)
            {
                fprintf(stderr, "read top_name failed %d\n", nscan);
                fclose(fp);
                return -1;
            }

            fprintf(outparamfp, " %s/%s", ns.c_str(), top_name);
        }

        // copy param dict string
        int ch;
        while ((ch = fgetc(fp)) != EOF && ch != '\n')
            fputc(ch, outparamfp);
        fputc('\n', outparamfp);
    }

    if (ferror(fp))
    {
        fprintf(stderr, "read %s failed\n", parampath);
        fclose(fp);
        return -1;
    }

    fclose(fp);

    return 0;
}

static int copy_bin(const char* binpath, FILE* outbinfp)
{
    FILE* fp = fopen(binpath, "rb");

    if (!fp)
    {
        fprintf(stderr, "fopen %s failed\n", binpath);
        return -1;
    }

    char buffer[4096];
    while (1)
    {
        size_t nread = fread(buffer, 1, sizeof(buffer), fp);
        if (nread == 0)
            break;

        if (fwrite(buffer, 1, nread, outbinfp) != nread)
        {
            fprintf(stderr, "copy %s incomplete\n", binpath);
            fclose(fp);
            return -1;
        }
    }

    if (ferror(fp))
    {
        fprintf(stderr, "read %s failed\n", binpath);
        fclose(fp);
        return -1;
    }

    fclose(fp);

    return 0;
}

int main(int argc, char** argv)
{
    if (argc < 7 || (argc - 1) % 2 != 0)
    {
        fprintf(stderr, "Usage: %s [param1] [bin1] [param2] [bin2] ... [outparam] [outbin]\n", argv[0]);
        return -1;
    }

    const char* outparampath = argv[argc - 2];
    const char* outbinpath = argv[argc - 1];

    // check file identity before truncating either output
    FileInfo outparam_info;
    FileInfo outbin_info;
    const bool has_outparam = get_file_info(outparampath, outparam_info);
    const bool has_outbin = get_file_info(outbinpath, outbin_info);
    for (int i = 1; i < argc - 2; i++)
    {
        FileInfo info;
        if (!get_file_info(argv[i], info))
        {
            fprintf(stderr, "stat %s failed\n", argv[i]);
            return -1;
        }

        if ((has_outparam && same_file(outparam_info, info)) || (has_outbin && same_file(outbin_info, info)))
        {
            fprintf(stderr, "cannot copy %s to itself\n", argv[i]);
            return -1;
        }
    }

    if (has_outparam && has_outbin && same_file(outparam_info, outbin_info))
    {
        fprintf(stderr, "param and bin outputs must be different files\n");
        return -1;
    }

    FILE* outparamfp = fopen(outparampath, "wb");
    if (!outparamfp)
    {
        fprintf(stderr, "fopen %s failed\n", outparampath);
        return -1;
    }

    if (!has_outbin && get_file_info(outbinpath, outbin_info))
    {
        fprintf(stderr, "param and bin outputs must be different files\n");
        fclose(outparamfp);
        return -1;
    }

    FILE* outbinfp = fopen(outbinpath, "wb");
    if (!outbinfp)
    {
        fprintf(stderr, "fopen %s failed\n", outbinpath);
        fclose(outparamfp);
        return -1;
    }

    // magic
    fprintf(outparamfp, "7767517\n");

    // layer count and blob count placeholder
    // 99999 is large enough I think  --- nihui
    fprintf(outparamfp, "           \n");

    int total_layer_count = 0;
    int total_blob_count = 0;

    const int model_count = (argc - 3) / 2;

    for (int i = 0; i < model_count; i++)
    {
        const char* parampath = argv[i * 2 + 1];
        const char* binpath = argv[i * 2 + 2];

        int ret = copy_param(parampath, outparamfp, &total_layer_count, &total_blob_count);
        if (ret == 0)
            ret = copy_bin(binpath, outbinfp);

        if (ret != 0)
        {
            fclose(outparamfp);
            fclose(outbinfp);
            return -1;
        }
    }

    // the real layer count and blob count
    if (fseek(outparamfp, 0, SEEK_SET) != 0)
    {
        fprintf(stderr, "seek %s failed\n", outparampath);
        fclose(outparamfp);
        fclose(outbinfp);
        return -1;
    }
    fprintf(outparamfp, "7767517\n");
    fprintf(outparamfp, "%d %d", total_layer_count, total_blob_count);

    const bool write_error = ferror(outparamfp) || ferror(outbinfp);
    const int param_close = fclose(outparamfp);
    const int bin_close = fclose(outbinfp);
    if (write_error || param_close != 0 || bin_close != 0)
    {
        fprintf(stderr, "write %s or %s failed\n", outparampath, outbinpath);
        return -1;
    }

    return 0;
}
