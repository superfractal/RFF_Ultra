//
// Created by Merutilm on 2025-05-14.
// Modified by Opus 5.5 on 2026-11-22
//

#pragma once

namespace merutilm::rff2 {
    class RFF2;
    struct FnFile {
        static void saveShader(RFF2 &app);
        static void saveMap(RFF2 &app);
        static void saveImage(RFF2 &app);
        static void saveLocation(RFF2 &app);
        static void saveReference(RFF2 &app);
        static void saveSettings(RFF2 &app);
        static void loadShader(RFF2 &app);
        static void loadMap(RFF2 &app);
        static void loadLocation(RFF2 &app);
        static void loadReference(RFF2 &app);
        static void autoSaveBackup(RFF2 &app);
    };
}
