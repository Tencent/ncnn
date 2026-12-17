// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

Module['preRun'] = Module['preRun'] || [];
Module['preRun'].push(function() {
    const fs = require('fs');
    const path = require('path');
    const build = path.dirname(__dirname);
    const output = fs.mkdtempSync(path.join(build, 'gcov.'));

    // keep each test's gcda files next to the matching gcno files
    for (const dir of ['src', 'tests'])
    {
        const root = path.join(build, dir);
        for (const file of fs.readdirSync(root, {recursive: true}))
        {
            if (!file.endsWith('.gcno'))
                continue;

            const target = path.join(output, dir, file);
            fs.mkdirSync(path.dirname(target), {recursive: true});
            fs.linkSync(path.join(root, file), target);
        }
    }

    // llvm embeds absolute paths in the instrumented objects
    FS.mkdirTree(build);
    FS.mount(NODEFS, {root: output}, build);
});
