using System.Windows;
using System.Windows.Media;
using BloodborneLauncher.Core;
using Wpf.Ui.Appearance;

namespace BloodborneLauncher.Views
{
    /// <summary>
    /// Colour themes (Settings › Appearance › Theme, live): an accent for everything interactive and
    /// a faint tint of it in the surfaces, merged over Charcoal.xaml / Glass.xaml as one more
    /// dictionary of the same brush keys. Default is no dictionary at all: the look as designed.
    /// </summary>
    public static class LauncherTheme
    {
        public static readonly Choice[] Themes =
        {
            new(L.T("Lanternlight (Default)"), "default", L.T("Deep obsidian stone with warm amber lantern glow")),
            new(L.T("Blood Moon"), "crimson", L.T("Deep crimson blood-moon wash")),
            new(L.T("Moonlight"), "moon", L.T("Pale blue, like the Moonlight Greatsword")),
            new(L.T("Hunters' Ember"), "amber", L.T("Richer molten lamplight gold")),
            new(L.T("Arcane Nightmare"), "nightmare", L.T("Eldritch arcane violet")),
            new(L.T("Forbidden Woods"), "verdant", L.T("Deep verdant forest emerald")),
            new(L.T("Custom"), "custom", L.T("Your own colour, below")),
        };

        private static readonly Color DefaultAccent = Color.FromRgb(0xD9, 0x8E, 0x2B);

        private static readonly Dictionary<string, Color> Accents = new()
        {
            ["crimson"] = Color.FromRgb(0xC4, 0x1E, 0x3A),
            ["moon"] = Color.FromRgb(0x76, 0xC2, 0xF0),
            ["amber"] = Color.FromRgb(0xE8, 0x9C, 0x30),
            ["nightmare"] = Color.FromRgb(0x9C, 0x6A, 0xE8),
            ["verdant"] = Color.FromRgb(0x3F, 0xB4, 0x74),
        };

        public const string DefaultCustomColour = "#D98E2B";

        private static ResourceDictionary? _overlay;

        /// <summary>The theme's accent; null for Yharnam Obsidian default (uses DefaultAccent on controls).</summary>
        public static Color? Accent(LauncherSettings s)
        {
            var theme = s.Str("ui_theme");
            if (theme == "custom")
                return ParseColour(s.Str("ui_theme_colour"));
            return Accents.TryGetValue(theme, out var colour) ? colour : null;
        }

        public static Color? ParseColour(string text)
        {
            text = text.Trim();
            if (text.Length is 6 or 8 && !text.StartsWith('#')) text = "#" + text;
            try
            {
                return ColorConverter.ConvertFromString(text) is Color c ? Color.FromRgb(c.R, c.G, c.B) : null;
            }
            catch (FormatException)
            {
                return null;
            }
        }

        /// <summary>Applies the saved theme; glass: the Modern layout's dictionary is in use.</summary>
        public static void Apply(LauncherSettings s, bool glass)
        {
            var resources = Application.Current.Resources;
            if (_overlay != null)
            {
                resources.MergedDictionaries.Remove(_overlay);
                _overlay = null;
            }
            var accent = Accent(s);
            if (accent is not { } a)
            {
                // Yharnam Obsidian default: apply Blood Moon crimson to WPF-UI controls (toggles,
                // primary Play button, sliders) while keeping the crafted Charcoal/Glass dictionaries.
                ApplicationAccentColorManager.Apply(DefaultAccent, ApplicationTheme.Dark);
                return;
            }
            ApplicationAccentColorManager.Apply(a, ApplicationTheme.Dark);

            var d = new ResourceDictionary();
            void Solid(string key, Color c) => d[key] = Freeze(new SolidColorBrush(c));
            Solid("AccentTextFillColorPrimaryBrush", Mix(a, Colors.White, 0.28));
            Solid("GoldAccentBrush", Mix(Color.FromRgb(0xE8, 0xC2, 0x84), a, 0.25));
            if (glass)
            {
                d["SegmentSelectedBrush"] = Freeze(new LinearGradientBrush(WithAlpha(Mix(a, Colors.White, 0.14), 0xE6),
                    WithAlpha(Mix(a, Colors.Black, 0.24), 0xCC), 45));
                Solid("WindowBaseBrush", Mix(Color.FromRgb(0x0B, 0x08, 0x10), a, 0.12));
                Solid("PillTrackBrush", WithAlpha(Mix(Color.FromRgb(0x0D, 0x09, 0x12), a, 0.16), 0xB0));
            }
            else
            {
                d["SegmentSelectedBrush"] = Freeze(new LinearGradientBrush(Mix(a, Colors.White, 0.08),
                    Mix(a, Colors.Black, 0.25), 45));
                Solid("WindowBaseBrush", Mix(Color.FromRgb(0x13, 0x10, 0x17), a, 0.08));
                Solid("ContentAreaBrush", Mix(Color.FromRgb(0x18, 0x14, 0x1D), a, 0.08));
                Solid("CardBackgroundFillColorDefaultBrush", Mix(Color.FromRgb(0x20, 0x1B, 0x26), a, 0.09));
                Solid("CardStrokeColorDefaultBrush", Mix(Color.FromRgb(0x36, 0x2B, 0x3B), a, 0.16));
                Solid("SidebarItemSelectedBrush", Mix(Color.FromRgb(0x2B, 0x1A, 0x28), a, 0.28));
                Solid("SidebarItemHoverBrush", Mix(Color.FromRgb(0x24, 0x1C, 0x2B), a, 0.12));
                Solid("PillTrackBrush", Mix(Color.FromRgb(0x11, 0x0D, 0x15), a, 0.07));
                Solid("DialogBackgroundBrush", Mix(Color.FromRgb(0x1E, 0x18, 0x24), a, 0.08));
                Solid("PanelDeepBrush", Mix(Color.FromRgb(0x0E, 0x0B, 0x12), a, 0.05));
            }
            resources.MergedDictionaries.Add(d);
            _overlay = d;
        }

        /// <summary>The backdrop shade's colour (the dark wash over the background picture).</summary>
        public static Color ShadeColour(LauncherSettings s) =>
            Accent(s) is { } a ? Mix(Color.FromRgb(0x0B, 0x0A, 0x0D), a, 0.14) : Color.FromRgb(0x0D, 0x0B, 0x0E);

        public static Color Mix(Color from, Color to, double amount) => Color.FromRgb(
            (byte)Math.Round(from.R + (to.R - from.R) * amount),
            (byte)Math.Round(from.G + (to.G - from.G) * amount),
            (byte)Math.Round(from.B + (to.B - from.B) * amount));

        public static Color WithAlpha(Color c, byte alpha) => Color.FromArgb(alpha, c.R, c.G, c.B);

        private static T Freeze<T>(T brush) where T : Freezable
        {
            brush.Freeze();
            return brush;
        }
    }
}
