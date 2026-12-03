// antd ConfigProvider that follows the theme switch live.
// SPDX-License-Identifier: MIT

import React, { useEffect, useState } from 'react';
import ConfigProvider from 'antd/lib/config-provider';

import { getAntdTheme } from './antd-theme';
import { THEME_CHANGE_EVENT } from './theme-state';

export default function ThemeProvider({ children }: { children: React.ReactNode }): JSX.Element {
    const [theme, setTheme] = useState(getAntdTheme);

    useEffect(() => {
        const update = (): void => setTheme(getAntdTheme());
        window.addEventListener(THEME_CHANGE_EVENT, update);
        return () => window.removeEventListener(THEME_CHANGE_EVENT, update);
    }, []);

    return <ConfigProvider theme={theme}>{children}</ConfigProvider>;
}
