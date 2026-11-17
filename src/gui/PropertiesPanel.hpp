#pragma once

#include "gui/MenuModule.hpp"

#include <cstdint>
#include <functional>
#include <memory>

struct RenderSettings;

// "View > Properties": a window for editing the viewer's RenderSettings
// (SH degree, Gaussian scale modifier, background, near cull, binning).
// The panel edits the settings in place and calls back after every change so
// the viewer can re-render.
class PropertiesPanel : public MenuModule {
public:
    using ChangedCallback = std::function<void()>;

    // `settings` must outlive the panel.
    static std::unique_ptr<PropertiesPanel> create(RenderSettings& settings, ChangedCallback onChanged);
    bool init(RenderSettings& settings, ChangedCallback onChanged);

    const char* menuName() const override { return "View"; }
    int menuOrder() const override { return 10; }
    void drawMenuItems() override;
    void drawWindows() override;

    // SH degree stored in the loaded scene (bounds the degree slider); -1 when none is loaded.
    void setSceneShDegree(int degree) { m_sceneShDegree = degree; }
    void setVisible(bool visible) { m_visible = visible; }

private:
    PropertiesPanel() = default;

    RenderSettings* m_settings = nullptr;
    std::unique_ptr<RenderSettings> m_initial; // settings at startup, for "Reset"
    ChangedCallback m_onChanged;
    int m_sceneShDegree = -1;
    bool m_visible = false;
};
