//
// Created by Merutilm on 2025-08-13.
// Modified by Opus 5.5 on 2026-11-23
//

#pragma once
#include <vulkan-helper/base/pch.hpp>

namespace merutilm::vkh {
    struct logger {
        logger() = delete;

        // Set to false in headless programs: errors and questions then go to the console only.
        static inline bool dialogs = true;

        template<typename... Args>
        static void log_err_silent(std::format_string<Args...> message, Args &&...args) {
            const std::tm tm = get_tm();
            std::cerr << current_put_time(&tm) << " | " << std::format(message, std::forward<Args>(args)...) << "\n"
                      << std::flush;
        }


        template<typename... Args>
        static void log_err(std::format_string<Args...> message, Args &&...args) {
            log_err_silent(message, std::forward<Args>(args)...);
            if (!dialogs) {
                return;
            }
            std::string fmt = std::format(message, std::forward<Args>(args)...);
#ifdef _WIN32
            MessageBox(nullptr, fmt.data(), "Error", MB_ICONERROR | MB_OK);
#endif
#ifdef __linux__
            gtk_init_check(nullptr, nullptr);
            GtkWidget *dialog = gtk_message_dialog_new(nullptr, GTK_DIALOG_MODAL, GTK_MESSAGE_ERROR, GTK_BUTTONS_OK,
                                                       "%s", fmt.data());
            gtk_window_set_title(GTK_WINDOW(dialog), "Error");
            gtk_widget_show_all(dialog);
            gtk_dialog_run(GTK_DIALOG(dialog));
            gtk_widget_destroy(dialog);

            while (gtk_events_pending())
                gtk_main_iteration();
#endif
        }

        template<typename... Args>
        static bool messagebox_yn(const std::string &title, std::format_string<Args...> message, Args &&...args) {
            std::string fmt = std::format(message, std::forward<Args>(args)...);
            if (!dialogs) {
                log_err_silent("{} : {} (no dialog, answered Cancel)", title, fmt);
                return false;
            }
#ifdef _WIN32
            int result = MessageBox(nullptr, fmt.data(), title.data(), MB_ICONWARNING | MB_OKCANCEL);
            return result == IDOK;
#endif
#ifdef __linux__
            gtk_init_check(nullptr, nullptr);
            GtkWidget *dialog = gtk_message_dialog_new(nullptr, GTK_DIALOG_MODAL, GTK_MESSAGE_WARNING,
                                                       GTK_BUTTONS_OK_CANCEL, "%s", fmt.data());
            gtk_window_set_title(GTK_WINDOW(dialog), title.data());
            gtk_widget_show_all(dialog);
            const gint response = gtk_dialog_run(GTK_DIALOG(dialog));
            gtk_widget_destroy(dialog);

            while (gtk_events_pending())
                gtk_main_iteration();
            return response == GTK_RESPONSE_OK;
#endif
        }

        template<typename... Args>
        static void log(std::format_string<Args...> message, Args &&...args) {
            const std::tm tm = get_tm();
            std::cout << current_put_time(&tm) << " | " << std::format(message, std::forward<Args>(args)...) << "\n"
                      << std::flush;
        }

        static std::tm get_tm() {
            const auto t = std::chrono::system_clock::now();
            const auto time = std::chrono::system_clock::to_time_t(t);
            std::tm tm = {};
#ifdef _WIN32
            localtime_s(&tm, &time);
#elif __linux__
            localtime_r(&time, &tm);
#endif
            return tm;
        }

        static std::string current_put_time(const std::tm *const tm) {
            std::ostringstream oss;
            oss << std::put_time(tm, "%Y/%m/%d, %H:%M:%S");
            return oss.str();
        }
    };
} // namespace merutilm::vkh
