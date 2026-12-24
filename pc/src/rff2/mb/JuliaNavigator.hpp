//
// Modified by GPT-6 on 2026-12-21, 2026-12-23, 2026-12-24
//

// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "../settings/ExpLocatorSettings.hpp"
#include <complex>
#include <memory>
#include <stop_token>
#include <string>
#include <vector>

namespace merutilm::rff2 {
    struct MB2ReferenceBase;
    class JuliaReferencePlan;

    struct JuliaLocation {
        std::string real, imag;
        double zoom;
        int period;
        std::shared_ptr<JuliaReferencePlan> plan{};
    };

    struct JuliaSite {
        std::complex<double> point;
        int period;
        double zoom;
        std::string branch;
    };

    class JuliaPreview {
    public:
        using Point = std::complex<double>;
        virtual ~JuliaPreview() = default;
        virtual double overviewSpan() const = 0;
        virtual std::vector<float> preview(int size, Point center, double span, std::stop_token stop) const = 0;
    };

    class JuliaNavigator : public JuliaPreview {
    public:
        using Page = std::shared_ptr<const JuliaNavigator>;
        static Page start(const MB2ReferenceBase &ref, unsigned threads, std::stop_token stop,
                          const ExpLocatorSettings &options = {});
        virtual int period() const = 0;
        virtual const std::vector<JuliaSite> &sites() const = 0;
        virtual std::shared_ptr<const JuliaPreview> previewNext(size_t site, std::stop_token stop) const = 0;
        virtual JuliaLocation transfer(Point point, double span) const = 0;
        virtual JuliaLocation initialMinibrot() const = 0;
        virtual Page advance(size_t site, std::stop_token stop) const = 0;
        virtual JuliaLocation locate(size_t site, std::stop_token stop) const = 0;
    };
} // namespace merutilm::rff2
