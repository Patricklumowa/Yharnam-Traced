using System.Windows;
using System.Windows.Controls;
using BloodborneLauncher.Core;
using Wpf.Ui.Controls;
using TextBlock = System.Windows.Controls.TextBlock;

namespace BloodborneLauncher.Views
{
    /// <summary>
    /// Yharnam Traced Path Tracing configuration page: hardware ray-traced GI, ReSTIR, direct
    /// shadows, reflections, 3D froxel volumetric fog, and DLSS Ray Reconstruction (lantern.ini).
    /// </summary>
    public sealed class PathTracingPage : LauncherPage
    {
        private readonly List<UIElement> _ptDependent = new();

        public PathTracingPage() : base(L.T("Path Tracing"),
            L.T("Hardware ray-traced lighting, reflections and 3D froxel volumetrics. Toggle live in game with F9."))
        {
            // Signature header callout strip for Yharnam Traced RT capabilities.
            var banner = new Border
            {
                Margin = new Thickness(0, 10, 0, 4),
                Padding = new Thickness(16, 13, 16, 13),
                CornerRadius = new CornerRadius(SettingRow.Classic ? 8 : 14),
                BorderThickness = new Thickness(1),
            };
            banner.SetResourceReference(Border.BackgroundProperty, "HeroBackgroundBrush");
            banner.SetResourceReference(Border.BorderBrushProperty, "HeroBorderBrush");
            var headerGrid = new Grid();
            headerGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            headerGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            var info = new StackPanel { VerticalAlignment = VerticalAlignment.Center };
            var title = new TextBlock
            {
                Text = L.T("Full Hardware Path Tracing Pipeline"),
                FontSize = 14.5,
                FontWeight = FontWeights.SemiBold,
            };
            title.SetResourceReference(TextBlock.ForegroundProperty, "GoldAccentBrush");
            var sub = Text(L.T("4-byte SER GI · ReSTIR GI · Accurate Alpha/OMM Silhouettes · Depth-Culled 3D Froxel Fog · Live Toggle: F9"), "Muted");
            sub.Margin = new Thickness(0, 3, 0, 0);
            info.Children.Add(title);
            info.Children.Add(sub);
            headerGrid.Children.Add(info);
            var resetBtn = SmallButton(L.T("Reset defaults"), SymbolRegular.ArrowReset24, (_, _) => ResetDefaults());
            Grid.SetColumn(resetBtn, 1);
            headerGrid.Children.Add(resetBtn);
            banner.Child = headerGrid;
            Body.Children.Add(banner);

            Group(L.T("Core Ray Tracing"));
            ToggleRow(SymbolRegular.Sparkle24, L.T("Enable Path Tracing"),
                L.T("Hardware Vulkan Ray Tracing pipeline. Press F9 at any time in game to switch Path Tracing on or off live"),
                () => Ini.Get("pt_enabled", "1") != "0",
                v => { Ini.Set("pt_enabled", v ? "1" : "0"); UpdateEnabled(); });
            Track(ToggleRow(SymbolRegular.BrightnessHigh24, L.T("Ray-traced Global Illumination (GI)"),
                L.T("Multi-bounce diffuse indirect illumination from torches, lanterns, sky and moon using 4-byte SER + ReSTIR GI"),
                () => Ini.Get("pt_gi", "1") != "0", v => Ini.Set("pt_gi", v ? "1" : "0")));
            Track(ToggleRow(SymbolRegular.WeatherSunny24, L.T("Ray-traced Direct Lighting & Shadows"),
                L.T("Physically accurate soft penumbra shadows across moon, torches, lanterns and fires with crisp OMM foliage silhouettes"),
                () => Ini.Get("pt_direct", "1") != "0", v => Ini.Set("pt_direct", v ? "1" : "0")));
            Track(ToggleRow(SymbolRegular.Eye24, L.T("Ray-traced Reflections"),
                L.T("Hardware ray-traced specular reflections on wet cobblestones, blood, metallic armor and mirrors"),
                () => Ini.Get("pt_reflect", "1") != "0", v => Ini.Set("pt_reflect", v ? "1" : "0")));
            Track(ToggleRow(SymbolRegular.WeatherFog24, L.T("3D Froxel Volumetric Fog & Godrays"),
                L.T("Depth-culled 3D froxel volumetric lighting and scattering shafts through Yharnam's mist"),
                () => Ini.Get("pt_fog", "1") != "0", v => Ini.Set("pt_fog", v ? "1" : "0")));
            Track(ToggleRow(SymbolRegular.BrainCircuit24, L.T("DLSS Ray Reconstruction (RR)"),
                L.T("NVIDIA Transformer AI denoiser for path-traced GI, shadows and reflections on RTX GPUs"),
                () => Ini.Get("pt_dlss_rr", "1") != "0", v => Ini.Set("pt_dlss_rr", v ? "1" : "0")));

            Group(L.T("Ray Budget & Performance"));
            Track(IniCombo(SymbolRegular.Gauge24, L.T("GI ray density"),
                L.T("Checkerboard 2x1 halves GI ray cost while ReSTIR + DLSS-RR preserve crisp indirect lighting"),
                Choices.PtGiDensity, "pt_gi_sparse"));
            Track(IniCombo(SymbolRegular.Layer24, L.T("GI bounce depth"),
                L.T("How many times indirect light bounces inside Yharnam's gothic interiors"),
                Choices.PtGiBounces, "pt_gi_bounces"));
            Track(SliderRow(SymbolRegular.Timer24, L.T("Adaptive RT frame target (ms)"),
                L.T("Target GPU budget before adaptive ray scaling engages (15.0 ms ≈ 66 FPS; 0 disables scaling)"),
                0.0, 33.0, 0.5,
                () => ParseDouble(Ini.Get("pt_adaptive_ms", "15.0"), 15.0),
                v => Ini.Set("pt_adaptive_ms", v.ToString("0.0", System.Globalization.CultureInfo.InvariantCulture)),
                format: "0.0' ms'", valueWidth: 68));

            Group(L.T("Lighting & Atmosphere"));
            PtSlider(SymbolRegular.BrightnessHigh24, L.T("GI intensity"), "pt_gi_strength", 0.0, 2.5, 0.05, 1.00);
            PtSlider(SymbolRegular.Sparkle24, L.T("Reflection intensity"), "pt_reflect_strength", 0.0, 4.0, 0.05, 2.50);
            PtSlider(SymbolRegular.DarkTheme24, L.T("Shadow darkness"), "pt_shadow_strength", 0.0, 1.0, 0.05, 0.75);
            PtSlider(SymbolRegular.CircleHalfFill24, L.T("Point-light shadow softness"), "pt_point_softness", 0.2, 2.5, 0.05, 1.00);
            PtSlider(SymbolRegular.Lightbulb24, L.T("Fire & lantern intensity"), "pt_fire_intensity", 0.0, 2.5, 0.05, 1.00);
            PtSlider(SymbolRegular.WeatherMoon24, L.T("Moonlight intensity"), "pt_moon_intensity", 0.0, 2.5, 0.05, 1.00);
            Track(SliderRow(SymbolRegular.WeatherMoon24, L.T("Moon angular radius (°)"),
                L.T("Larger moon angles produce softer moonlit shadow penumbras"),
                0.2, 5.0, 0.1,
                () => ParseDouble(Ini.Get("pt_moon_angle", "1.5"), 1.5),
                v => Ini.Set("pt_moon_angle", v.ToString("0.0", System.Globalization.CultureInfo.InvariantCulture)),
                format: "0.0'°'", valueWidth: 56));
            PtSlider(SymbolRegular.WeatherFog24, L.T("Volumetric fog density"), "pt_fog_strength", 0.0, 2.0, 0.05, 0.35);
            PtSlider(SymbolRegular.WeatherSunny24, L.T("Godray shaft intensity"), "pt_fog_shaft", 0.0, 2.0, 0.05, 0.52);
            Track(SliderRow(SymbolRegular.Pulse24, L.T("Lantern & torch sway"),
                L.T("0.000 keeps all lanterns, torches and fires rock-steady with zero shadow jitter"),
                0.0, 1.0, 0.025,
                () => ParseDouble(Ini.Get("pt_flame_sway", "0.000"), 0.0),
                v => Ini.Set("pt_flame_sway", v.ToString("0.000", System.Globalization.CultureInfo.InvariantCulture)),
                format: "0.000", valueWidth: 60));

            UpdateEnabled();
        }

        private void Track(object? _)
        {
            if (Body.Children.Count > 0) _ptDependent.Add(Body.Children[^1]);
        }

        private void PtSlider(SymbolRegular icon, string title, string key, double min, double max, double step, double fallback) =>
            Track(SliderRow(icon, title, null, min, max, step,
                () => ParseDouble(Ini.Get(key, Fmt(fallback)), fallback),
                v => Ini.Set(key, Fmt(v))));

        private void UpdateEnabled()
        {
            var on = Ini.Get("pt_enabled", "1") != "0";
            foreach (var row in _ptDependent)
            {
                row.IsEnabled = on;
                row.Opacity = on ? 1.0 : 0.45;
            }
        }

        private void ResetDefaults()
        {
            if (!Prompt.Confirm(L.T("Reset Path Tracing defaults"),
                    L.T("Restore all Path Tracing toggles, ray budgets and atmosphere sliders to Yharnam Traced's tuned defaults?"),
                    L.T("Reset")))
                return;
            var defaults = new (string Key, string Value)[]
            {
                ("pt_enabled", "1"), ("pt_gi", "1"), ("pt_direct", "1"), ("pt_reflect", "1"),
                ("pt_dlss_rr", "1"), ("pt_fog", "1"), ("pt_gi_bounces", "2"), ("pt_gi_sparse", "2"),
                ("pt_adaptive_ms", "15.0"), ("pt_gi_strength", "1.00"), ("pt_reflect_strength", "2.50"),
                ("pt_shadow_strength", "0.75"), ("pt_fire_intensity", "1.00"), ("pt_moon_intensity", "1.00"),
                ("pt_moon_angle", "1.5"), ("pt_point_softness", "1.00"), ("pt_flame_sway", "0.000"),
                ("pt_fog_strength", "0.35"), ("pt_fog_shaft", "0.52"),
            };
            foreach (var (k, v) in defaults) Ini.Set(k, v);
            Ws.SaveSoon();
            Ws.Log(L.T("Path Tracing settings restored to Yharnam Traced defaults."), LogLevel.Good);
            MainWindow.Instance?.ReloadPages();
        }

        public override void OnShown() => UpdateEnabled();
    }
}
