//
// Created by Merutilm on 9/27/26.
// Modified by GPT-6 on 2026-12-18, 2026-12-24
//

#pragma once
namespace merutilm::rff2 {
    struct ExpLocatorSettings {
        static constexpr int MAX_EXTRA_DIGITS = 256;

        bool burst;
        bool fastEstimate = true;
        int aomlExtraDigits = 0;
        int jgmnExtraDigits = 0;
        int jproExtraDigits = 0;
    };
}
